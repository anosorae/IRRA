# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F

def _soft_select_region(region_feats, phrase_feats, tau=0.07):
    """
    以短语嵌入对所有 patch 做相似度注意力，返回加权区域特征与注意力权重。
    region_feats: (B, N, D)
    phrase_feats: (B, D)
    """
    # sim: (B, N)
    sim = torch.einsum("bnd,bd->bn", region_feats, phrase_feats)
    attn = torch.softmax(sim / tau, dim=1)
    # weighted region: (B, D)
    reg = torch.einsum("bn,bnd->bd", attn, region_feats)
    return reg, attn

def _masked_ce(logits, target_idx, mask):
    """
    掩码化 CrossEntropy（只在mask=1的样本上计算）。
    logits: (B, C)
    target_idx: (B,)  -1 表示无监督
    mask: (B,) in {0,1}
    """
    B = logits.shape[0]
    valid = (mask > 0.5) & (target_idx >= 0)
    if valid.sum() == 0:
        return logits.new_tensor(0.0), logits.new_tensor(0.0)
    v_idx = torch.nonzero(valid).squeeze(1)
    ce = F.cross_entropy(logits[v_idx], target_idx[v_idx], reduction="mean")
    # top-1 acc
    pred = logits[v_idx].argmax(dim=1)
    acc = (pred == target_idx[v_idx]).float().mean()
    return ce, acc

def compute_pair_align_loss(
    region_feats,                     # (B, N, D) patch区域特征
    color_head_logits,                # (B, N, C_color)
    item_head_logits,                 # (B, N, C_item)
    pos_head_logits,                  # (B, N, C_pos)
    pair_phrase_feats,                # (B, P, D) 短语嵌入（padding到P）
    pair_mask,                        # (B, P)     1有效，0padding
    pair_triplets,                    # dict with 'color_idx','item_idx','pos_idx' tensors (B, P)
    tau=0.07,
    w_color=1.0, w_item=1.0, w_pos=1.0,
):
    """
    对每个短语用注意力选择最相关patch，并对该patch做颜色/服饰/位置分类。
    未提及的维度（idx=-1）不计入损失。
    """
    B, N, D = region_feats.shape
    P = pair_phrase_feats.shape[1]

    total_color, total_item, total_pos = [], [], []
    acc_color, acc_item, acc_pos = [], [], []

    # 展开 batch 维：合并到 (B*P)
    # 将短语嵌入与mask展开
    pf = pair_phrase_feats.reshape(B*P, D)
    pm = pair_mask.reshape(B*P)  # (B*P,)
    # 三元组索引
    cidx = pair_triplets["color_idx"].reshape(B*P)
    iidx = pair_triplets["item_idx"].reshape(B*P)
    pidx = pair_triplets["pos_idx"].reshape(B*P)

    # 对每个短语选择其对应的 patch（soft attention）
    # 需要重复 region_feats 到 (B*P, N, D)
    rf = region_feats.unsqueeze(1).repeat(1, P, 1, 1).reshape(B*P, N, D)
    reg_sel, attn = _soft_select_region(rf, pf, tau=tau)  # reg_sel: (B*P, D), attn:(B*P,N)

    # 对该区域的各属性头进行分类（用注意力对logits做加权或直接取最大权重patch）
    # 这里采用注意力加权融合logits：logits_sel = sum(attn * logits)
    ch = color_head_logits.unsqueeze(1).repeat(1, P, 1, 1).reshape(B*P, N, -1)  # (B*P,N,Cc)
    ih = item_head_logits .unsqueeze(1).repeat(1, P, 1, 1).reshape(B*P, N, -1)  # (B*P,N,Ci)
    ph = pos_head_logits  .unsqueeze(1).repeat(1, P, 1, 1).reshape(B*P, N, -1)  # (B*P,N,Cp)

    ch_sel = torch.einsum("bn, bnc -> bc", attn, ch)  # (B*P,Cc)
    ih_sel = torch.einsum("bn, bnc -> bc", attn, ih)  # (B*P,Ci)
    ph_sel = torch.einsum("bn, bnc -> bc", attn, ph)  # (B*P,Cp)

    # 构造样本级mask（短语有效才参与）
    smask = pm.clone()

    # 计算掩码化 CE 与精度
    loss_c, acc_c = _masked_ce(ch_sel, cidx, smask)
    loss_i, acc_i = _masked_ce(ih_sel, iidx, smask)
    loss_p, acc_p = _masked_ce(ph_sel, pidx, smask)

    # 汇总
    loss = w_color*loss_c + w_item*loss_i + w_pos*loss_p
    return {
        "pair_color_loss": loss_c,
        "pair_item_loss":  loss_i,
        "pair_pos_loss":   loss_p,
        "pair_align_loss": loss,
        "pair_color_acc":  acc_c,
        "pair_item_acc":   acc_i,
        "pair_pos_acc":    acc_p,
    }