import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_sdm(image_fetures, text_fetures, pid, logit_scale, image_id=None, factor=0.3, epsilon=1e-8):
    """
    Similarity Distribution Matching
    """
    batch_size = image_fetures.shape[0]
    pid = pid.reshape((batch_size, 1)) # make sure pid size is [batch_size, 1]
    pid_dist = pid - pid.t()
    labels = (pid_dist == 0).float()

    if image_id != None:
        # print("Mix PID and ImageID to create soft label.")
        image_id = image_id.reshape((-1, 1))
        image_id_dist = image_id - image_id.t()
        image_id_mask = (image_id_dist == 0).float()
        labels = (labels - image_id_mask) * factor + image_id_mask
        # labels = (labels + image_id_mask) / 2

    image_norm = image_fetures / image_fetures.norm(dim=1, keepdim=True)
    text_norm = text_fetures / text_fetures.norm(dim=1, keepdim=True)

    t2i_cosine_theta = text_norm @ image_norm.t()
    i2t_cosine_theta = t2i_cosine_theta.t()

    text_proj_image = logit_scale * t2i_cosine_theta
    image_proj_text = logit_scale * i2t_cosine_theta

    # normalize the true matching distribution
    labels_distribute = labels / labels.sum(dim=1)

    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))

    loss = torch.mean(torch.sum(i2t_loss, dim=1)) + torch.mean(torch.sum(t2i_loss, dim=1))

    return loss


def compute_mlm(scores, labels):
    ce = nn.CrossEntropyLoss(ignore_index=0)
    return ce(scores, labels)


def compute_itc(image_features, text_features, logit_scale):
    """
    image-text contrastive (ITC) loss, InfoNCE
    """
    batch_size = image_features.shape[0]
    labels = torch.arange(start=0, end=batch_size, dtype=torch.int64)
    labels = labels.to(image_features.device)

    
    # normalized features
    image_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=-1, keepdim=True)

    # cosine similarity as logits
    logits_per_image = logit_scale * image_norm @ text_norm.t()
    logits_per_text = logits_per_image.t()

    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t =F.cross_entropy(logits_per_text, labels)
    loss = (loss_i +  loss_t)/2

    return loss


def compute_id(image_logits, text_logits, labels):
    """
    Instance loss proposed at http://arxiv.org/abs/1711.05535
    """
    criterion = nn.CrossEntropyLoss(reduction="mean")

    loss = criterion(image_logits, labels) + criterion(text_logits, labels)
    
    return loss / 2


def compute_cmpm(image_embeddings, text_embeddings, labels, epsilon=1e-8):
    """
    Cross-Modal Projection Matching Loss(CMPM)
    :param image_embeddings: Tensor with dtype torch.float32
    :param text_embeddings: Tensor with dtype torch.float32
    :param labels: Tensor with dtype torch.int32
    :return:
        i2t_loss: cmpm loss for image projected to text
        t2i_loss: cmpm loss for text projected to image
        pos_avg_sim: average cosine-similarity for positive pairs
        neg_avg_sim: averate cosine-similarity for negative pairs
    """

    batch_size = image_embeddings.shape[0]
    labels_reshape = torch.reshape(labels, (batch_size, 1))
    labels_dist = labels_reshape - labels_reshape.t()
    labels_mask = (labels_dist == 0).float()

    image_norm = image_embeddings / image_embeddings.norm(dim=1, keepdim=True)
    text_norm = text_embeddings / text_embeddings.norm(dim=1, keepdim=True)
    image_proj_text = torch.matmul(image_embeddings, text_norm.t())
    text_proj_image = torch.matmul(text_embeddings, image_norm.t())

    # normalize the true matching distribution
    labels_mask_norm = labels_mask / labels_mask.norm(dim=1)

    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_mask_norm + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_mask_norm + epsilon))

    cmpm_loss = torch.mean(torch.sum(i2t_loss, dim=1)) + torch.mean(torch.sum(t2i_loss, dim=1))

    return cmpm_loss

def compute_attr_color(image_logits, target_dist, mask):
    """
    颜色对齐：当文本提及颜色时，对整组进行分类。
    image_logits: (B, C)
    target_dist:  (B, C) one-hot或多热点归一分布
    mask:         (B, C) 若文本提及颜色则为1，否则全0（整组会是全1或全0）
    Loss: 掩码化的 KL/CrossEntropy；使用log_softmax对预测分布做KL到target_dist。
    """
    # 预测分布
    logp = F.log_softmax(image_logits, dim=1)  # (B, C)
    loss = (target_dist * logp)  # (B, C)
    loss = -loss  # NLL
    loss = (loss * mask).sum() / (mask.sum() + 1e-8)
    # 精度：top-1 在有标签时统计
    pred = image_logits.argmax(dim=1)  # (B,)
    target_idx = target_dist.argmax(dim=1)  # (B,)
    acc_mask = (mask.sum(dim=1) > 0).float()
    acc = ((pred == target_idx).float() * acc_mask).sum() / (acc_mask.sum() + 1e-8)
    return loss, acc

def compute_attr_pos(image_logits, target_dist, mask):
    """
    位置对齐：同颜色逻辑。
    """
    logp = F.log_softmax(image_logits, dim=1)
    loss = -(target_dist * logp)
    loss = (loss * mask).sum() / (mask.sum() + 1e-8)
    pred = image_logits.argmax(dim=1)
    target_idx = target_dist.argmax(dim=1)
    acc_mask = (mask.sum(dim=1) > 0).float()
    acc = ((pred == target_idx).float() * acc_mask).sum() / (acc_mask.sum() + 1e-8)
    return loss, acc

def compute_attr_items(image_logits, target_multi_hot, item_mask):
    """
    服饰项对齐：只奖励文本中明确提及的项（mask=1的索引）；未提及项不惩罚。
    image_logits:      (B, I)
    target_multi_hot:  (B, I) 仅正例索引=1，其它=0
    item_mask:         (B, I) 与 target 一致的位置=1，其它=0（未提及项=0）
    Loss: 掩码化 BCEWithLogits（只对正例计算）。
    """
    bce = nn.BCEWithLogitsLoss(reduction='none')
    raw = bce(image_logits, target_multi_hot.float())  # (B, I)
    loss = (raw * item_mask).sum() / (item_mask.sum() + 1e-8)
    # 精度：对有正例的样本，统计每个正例项是否预测为正（logits>0）
    pred_pos = (image_logits > 0).float()
    correct = ((pred_pos == target_multi_hot.float()) * item_mask).sum()
    total = item_mask.sum()
    acc = correct / (total + 1e-8)
    return loss, acc