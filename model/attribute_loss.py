# model/attribute_loss.py
# Attribute-aware losses for IRRA
# Place this file in the repository: model/attribute_loss.py

import torch
import torch.nn.functional as F

EPS = 1e-6

def l2norm(x, dim=-1, eps=EPS):
    return x / (x.norm(dim=dim, keepdim=True).clamp(min=eps))


def compute_phrase_region_sims(phrase_feats, region_feats):
    """
    phrase_feats: (B, M, D)
    region_feats: (B, N, D)
    return sims: (B, M, N) cosine similarities
    """
    t = l2norm(phrase_feats)   # (B, M, D)
    r = l2norm(region_feats)   # (B, N, D)
    sims = torch.einsum('bmd,bnd->bmn', t, r)
    return sims


def select_pos_indices_and_mask(sims, phrase_mask, pos_thresh):
    """
    sims: (B, M, N)
    phrase_mask: (B, M) binary mask (1 valid phrase, 0 padded)
    returns:
      s_max: (B, M) max sim per phrase
      idx_max: (B, M) argmax index per phrase
      valid_mask: (B, M) boolean mask indicating phrase considered present (mask & s_max >= thresh)
    """
    s_max, idx_max = sims.max(dim=2)  # (B, M)
    valid_mask = (phrase_mask.bool()) & (s_max >= pos_thresh)
    return s_max, idx_max, valid_mask


def info_nce_phrase_region_loss(sims, idx_max, valid_mask, tau=0.07):
    """
    Vectorized InfoNCE over region negatives (intra-image).
    sims: (B, M, N)
    idx_max: (B, M)
    valid_mask: (B, M)
    returns scalar loss (mean over valid phrases)
    """
    B, M, N = sims.shape
    device = sims.device

    # Flatten rows B*M
    sims_flat = sims.view(B * M, N)            # (B*M, N)
    idx_flat = idx_max.view(B * M)             # (B*M,)
    valid_flat = valid_mask.view(B * M)        # (B*M,)

    # select only valid rows
    if valid_flat.sum() == 0:
        return sims.new_tensor(0.0, device=device)

    sims_valid = sims_flat[valid_flat]         # (P, N)
    idx_valid = idx_flat[valid_flat].long()    # (P,)

    # gather positive logits
    pos_logits = sims_valid[torch.arange(sims_valid.size(0), device=device), idx_valid]  # (P,)
    pos_logits = pos_logits / tau

    # mask out positive in negatives
    ar = torch.arange(N, device=device).view(1, 1, N)   # (1,1,N)
    idx_valid_expand = idx_valid.view(-1, 1)
    # build neg mask per row: True where negative
    neg_mask = (ar != idx_valid_expand.unsqueeze(-1))  # (P, N)
    # compute neg logits
    logits_valid = sims_valid / tau                     # (P, N)
    # mask negatives
    neg_logits = logits_valid.masked_fill(~neg_mask, float('-inf'))  # (P, N)
    # clamp for stability
    neg_logits = neg_logits.clamp(min=-1e9)
    neg_logsumexp = torch.logsumexp(neg_logits, dim=1)  # (P,)
    denom_logsumexp = torch.logaddexp(pos_logits, neg_logsumexp)  # (P,)
    loss_per = -(pos_logits - denom_logsumexp)
    loss = loss_per.mean()
    return loss


def attr_margin_loss(sims, idx_max, valid_mask, region_attr_logits, phrase_attr_labels,
                     margin=0.2, attr_conf_thresh=0.5):
    """
    margin ranking loss over attribute-inconsistent negatives.
    sims: (B, M, N)
    region_attr_logits: (B, N, C_attr)
    phrase_attr_labels: (B, M) int labels (>=0) or -1 for no attribute
    Returns scalar loss (mean over active attribute cases)
    """
    B, M, N = sims.shape
    device = sims.device

    # predicted attribute class and probs per region
    region_attr_probs = F.softmax(region_attr_logits, dim=-1)   # (B, N, C)
    region_attr_pred = region_attr_probs.argmax(dim=-1)         # (B, N)

    # masks
    has_attr = (phrase_attr_labels >= 0)                       # (B, M)
    active_mask = valid_mask & has_attr                        # (B, M)
    if active_mask.sum() == 0:
        return sims.new_tensor(0.0, device=device)

    sims_flat = sims.view(B * M, N)
    idx_flat = idx_max.view(B * M)
    phrase_attr_flat = phrase_attr_labels.view(B * M)
    active_flat = active_mask.view(B * M)
    active_idx = torch.nonzero(active_flat, as_tuple=False).squeeze(-1)  # indices in B*M

    # batch index per active row
    batch_idx = (active_idx // M).to(device)   # (P,)
    pos_indices = idx_flat[active_idx].long()  # (P,)
    true_attrs = phrase_attr_flat[active_idx].long()  # (P,)

    # gather per-active-row sims
    sims_active = sims_flat[active_idx]       # (P, N)
    pos_sims = sims_active[torch.arange(sims_active.size(0), device=device), pos_indices]  # (P,)

    # gather pred classes per corresponding batches
    pred_classes = region_attr_pred[batch_idx]   # (P, N)
    pred_probs = region_attr_probs[batch_idx]    # (P, N, C)

    # build attr_neg_mask where pred_class != true_attr
    true_attr_matrix = true_attrs.unsqueeze(1).expand(-1, N)   # (P, N)
    attr_neg_mask = (pred_classes != true_attr_matrix)        # (P, N)

    # optionally filter negs by predicted class confidence
    if attr_conf_thresh is not None:
        # prob for predicted class:
        pred_idx = pred_classes.unsqueeze(-1)  # (P, N, 1)
        pred_prob = torch.gather(pred_probs, dim=2, index=pred_idx).squeeze(-1)  # (P, N)
        attr_neg_mask = attr_neg_mask & (pred_prob >= attr_conf_thresh)

    # remove pos region from negs
    pos_onehot = F.one_hot(pos_indices, num_classes=N).bool()  # (P, N)
    attr_neg_mask = attr_neg_mask & (~pos_onehot)

    if attr_neg_mask.sum() == 0:
        return sims.new_tensor(0.0, device=device)

    # compute margin loss matrix
    sim_pos_expand = pos_sims.unsqueeze(1).expand(-1, N)    # (P, N)
    sim_negs = sims_active                                        # (P, N)
    margin_mat = F.relu(margin + sim_negs - sim_pos_expand)   # (P, N)
    margin_mat = margin_mat * attr_neg_mask.float()
    # weight by confidence (optional)
    if attr_conf_thresh is not None:
        pred_prob_masked = pred_prob * attr_neg_mask.float()   # (P, N)
        weighted = margin_mat * pred_prob_masked
        loss = weighted.sum() / (attr_neg_mask.sum().clamp(min=1.0))
    else:
        loss = margin_mat.sum() / (attr_neg_mask.sum().clamp(min=1.0))
    return loss


def attr_cls_loss(region_attr_logits, idx_max, phrase_attr_labels, valid_mask):
    """
    Cross-entropy on pos region attribute logits vs phrase attribute pseudo-label.
    region_attr_logits: (B, N, C)
    idx_max: (B, M)
    phrase_attr_labels: (B, M) (-1 means none)
    valid_mask: (B, M)
    """
    B, N, C = region_attr_logits.shape
    M = idx_max.shape[1]
    device = region_attr_logits.device

    idx_flat = idx_max.view(B * M)
    phrase_flat = phrase_attr_labels.view(B * M)
    valid_flat = valid_mask.view(B * M)
    has_attr_flat = (phrase_flat >= 0)
    active_flat = valid_flat & has_attr_flat

    if active_flat.sum() == 0:
        return region_attr_logits.new_tensor(0.0, device=device)

    active_idx = torch.nonzero(active_flat, as_tuple=False).squeeze(-1)  # indices in B*M
    batch_idx = (active_idx // M).to(device)
    pos_indices = idx_flat[active_idx].long()
    targets = phrase_flat[active_idx].long()

    chosen_logits = region_attr_logits[batch_idx, pos_indices]   # (P, C)
    loss = F.cross_entropy(chosen_logits, targets)
    return loss


def compute_attribute_loss(phrase_feats, phrase_mask, phrase_attr_labels,
                           region_feats, region_attr_logits,
                           pos_thresh=0.55, tau=0.07, margin=0.2, attr_conf_thresh=0.5,
                           weight_pos=5.0, weight_attrneg=1.0, weight_attrcls=1.0):
    """
    Wrapper: compute L_pos (InfoNCE), L_attr_neg (margin), L_attr_cls (CE)
    Inputs:
      phrase_feats: (B, M, D)
      phrase_mask: (B, M) binary
      phrase_attr_labels: (B, M) int labels for the attribute type (-1 for none)
      region_feats: (B, N, D)
      region_attr_logits: (B, N, C_attr)
    Returns dict of losses
    """
    sims = compute_phrase_region_sims(phrase_feats, region_feats)  # (B, M, N)
    s_max, idx_max, valid_mask = select_pos_indices_and_mask(sims, phrase_mask, pos_thresh)

    L_pos = info_nce_phrase_region_loss(sims, idx_max, valid_mask, tau=tau)
    L_attrneg = attr_margin_loss(sims, idx_max, valid_mask, region_attr_logits, phrase_attr_labels,
                                 margin=margin, attr_conf_thresh=attr_conf_thresh)
    L_attrcls = attr_cls_loss(region_attr_logits, idx_max, phrase_attr_labels, valid_mask)

    loss_total = weight_pos * L_pos + weight_attrneg * L_attrneg + weight_attrcls * L_attrcls
    return {
        'attr_total': loss_total,
        'attr_pos': L_pos,
        'attr_neg': L_attrneg,
        'attr_cls': L_attrcls
    }