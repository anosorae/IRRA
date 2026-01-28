from model import objectives
from .clip_model import Transformer, QuickGELU, LayerNorm, build_CLIP_from_openai_pretrained, convert_weights
import torch
import torch.nn as nn
from collections import OrderedDict

# Attribute-aware loss helper (ensure model/attribute_loss.py exists)
# Expected to expose: compute_attribute_loss(...)
from model.attribute_loss import compute_attribute_loss
from model.pair_align_loss import compute_pair_align_loss

class IRRA(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self._set_task()

        # load CLIP backbone
        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(
            args.pretrain_choice, args.img_size, args.stride_size
        )
        self.embed_dim = base_cfg['embed_dim']

        # temperature/logit scale (same convention as original)
        self.logit_scale = torch.ones([]) * (1 / args.temperature)

        # ID classification head (optional, used when 'id' in loss_names)
        if 'id' in self.current_task:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes)
            nn.init.normal_(self.classifier.weight.data, std=0.001)
            nn.init.constant_(self.classifier.bias.data, val=0.0)

        # MLM branch (unchanged from original)
        if 'mlm' in self.current_task:
            self.cross_attn = nn.MultiheadAttention(
                self.embed_dim,
                self.embed_dim // 64,
                batch_first=True
            )
            self.cross_modal_transformer = Transformer(
                width=self.embed_dim,
                layers=args.cmt_depth,
                heads=self.embed_dim // 64
            )
            scale = self.cross_modal_transformer.width ** -0.5

            self.ln_pre_t = LayerNorm(self.embed_dim)
            self.ln_pre_i = LayerNorm(self.embed_dim)
            self.ln_post = LayerNorm(self.embed_dim)

            proj_std = scale * ((2 * self.cross_modal_transformer.layers) ** -0.5)
            attn_std = scale
            fc_std = (2 * self.cross_modal_transformer.width) ** -0.5
            for block in self.cross_modal_transformer.resblocks:
                nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
                nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
                nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
                nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

            # init cross attn
            nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
            nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)

            self.mlm_head = nn.Sequential(
                OrderedDict([
                    ('dense', nn.Linear(self.embed_dim, self.embed_dim)),
                    ('gelu', QuickGELU()),
                    ('ln', LayerNorm(self.embed_dim)),
                    ('fc', nn.Linear(self.embed_dim, args.vocab_size))
                ])
            )
            nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
            nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)
        if ('pair' in self.current_task) or getattr(self.args, 'use_attr_loss', False):
            self.color_head = nn.Linear(self.embed_dim, getattr(self.args, 'num_color_classes', 11))
            self.item_head = nn.Linear(self.embed_dim, getattr(self.args, 'num_item_classes', 15))
            self.pos_head = nn.Linear(self.embed_dim, getattr(self.args, 'num_pos_classes', 7))
            for head in [self.color_head, self.item_head, self.pos_head]:
                nn.init.normal_(head.weight.data, std=0.001)
                nn.init.constant_(head.bias.data, 0.0)

        # Attribute classification head (used by attribute-aware loss)
        # Create when either flag enabled or 'attr' in loss names
        if getattr(self.args, 'use_attr_loss', False) or ('attr' in self.current_task):
            num_attr_classes = getattr(self.args, 'num_attr_classes', 11)
            self.attr_head = nn.Linear(self.embed_dim, num_attr_classes)
            nn.init.normal_(self.attr_head.weight.data, std=0.001)
            nn.init.constant_(self.attr_head.bias.data, val=0.0)

    def _set_task(self):
        loss_names = getattr(self.args, 'loss_names', '')
        self.current_task = [l.strip().lower() for l in loss_names.split('+') if l.strip()]
        print(f'Training Model with {self.current_task} tasks')

    def cross_former(self, q, k, v):
        x = self.cross_attn(
            self.ln_pre_t(q),
            self.ln_pre_i(k),
            self.ln_pre_i(v),
            need_weights=False
        )[0]
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.cross_modal_transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_post(x)
        return x

    def encode_image(self, image):
        x = self.base_model.encode_image(image)
        # return patch tokens; original uses [CLS] at index 0
        return x[:, 0, :].float()
        # return x.float() # for CLIP ResNet visual model

    def encode_text(self, text):
        x = self.base_model.encode_text(text)
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def forward(self, batch):
        """
        Forward returns a dict `ret` containing task losses and metrics.

        To enable attribute-aware loss, ensure:
          - args.use_attr_loss == True (或 'attr' 在 args.loss_names 中)
          - Dataset batch 提供:
              'phrase_feats' : Tensor (B, M, D)  文本切分后的短语嵌入（padding到M）
              'phrase_mask'  : Tensor (B, M)     有效短语=1，padding=0
              'phrase_attr_labels' : Tensor (B, M) 属性类别id；无属性=-1
        我们复用 base_model(images, caption_ids) 的 image_feats，避免重复图像前向。
        """
        ret = dict()

        images = batch['images']
        caption_ids = batch['caption_ids']
        # base_model(images, caption_ids) returns (image_feats, text_feats)
        image_feats, text_feats = self.base_model(images, caption_ids)
        # image_feats: (B, L, D) where index 0 is CLS token
        i_feats = image_feats[:, 0, :].float()
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()

        logit_scale = self.logit_scale
        ret.update({'temperature': 1 / logit_scale})

        if 'itc' in self.current_task:
            ret.update({'itc_loss': objectives.compute_itc(i_feats, t_feats, logit_scale)})

        if 'sdm' in self.current_task:
            ret.update({'sdm_loss': objectives.compute_sdm(i_feats, t_feats, batch['pids'], logit_scale)})

        if 'cmpm' in self.current_task:
            ret.update({'cmpm_loss': objectives.compute_cmpm(i_feats, t_feats, batch['pids'])})

        if 'id' in self.current_task:
            image_logits = self.classifier(i_feats.half()).float()
            text_logits = self.classifier(t_feats.half()).float()
            ret.update({'id_loss': objectives.compute_id(image_logits, text_logits, batch['pids']) * self.args.id_loss_weight})

            image_pred = torch.argmax(image_logits, dim=1)
            text_pred = torch.argmax(text_logits, dim=1)
            image_precision = (image_pred == batch['pids']).float().mean()
            text_precision = (text_pred == batch['pids']).float().mean()
            ret.update({'img_acc': image_precision})
            ret.update({'txt_acc': text_precision})

        if 'mlm' in self.current_task:
            mlm_ids = batch['mlm_ids']
            mlm_feats = self.base_model.encode_text(mlm_ids)

            x = self.cross_former(mlm_feats, image_feats, image_feats)
            x = self.mlm_head(x)  # [batch_size, text_len, vocab_size]

            scores = x.float().reshape(-1, self.args.vocab_size)
            mlm_labels = batch['mlm_labels'].reshape(-1)
            ret.update({'mlm_loss': objectives.compute_mlm(scores, mlm_labels) * self.args.mlm_loss_weight})

            pred = scores.max(1)[1]
            mlm_label_idx = torch.nonzero(mlm_labels)
            acc = (pred[mlm_label_idx] == mlm_labels[mlm_label_idx]).float().mean()
            ret.update({'mlm_acc': acc})

        if 'pair' in self.current_task:
            # 必需字段：pair_ids / pair_mask / 三元组索引
            pair_ids   = batch.get('pair_ids', None)          # (B, P, text_len)
            pair_mask  = batch.get('pair_mask', None)         # (B, P)
            color_idx  = batch.get('pair_color_idx', None)    # (B, P)
            item_idx   = batch.get('pair_item_idx', None)     # (B, P)
            pos_idx    = batch.get('pair_pos_idx', None)      # (B, P)
            if (pair_ids is not None) and (pair_mask is not None) and (color_idx is not None) and (item_idx is not None) and (pos_idx is not None):
                # 编码短语得到 (B,P,D)
                B, P, TL = pair_ids.shape
                pair_ids_flat = pair_ids.view(B*P, TL)
                pair_feats_flat = self.base_model.encode_text(pair_ids_flat)  # (B*P, TL, D_text)
                # 取每个短语的 [EOS] 或最大概率位（沿用主文本策略）：这里用 argmax
                # 注意：如果 base_model.encode_text 返回 (B, TL, D)，则选择 token 对应嵌入
                # 原仓库主文本取 argmax over caption_ids 的位置；这里同理
                # 为简单起见，取最后一个非零 token 的嵌入
                idxs = (pair_ids_flat != 0).long().sum(dim=1) - 1  # (B*P,)
                pf = pair_feats_flat[torch.arange(B*P), idxs]      # (B*P, D)
                pair_phrase_feats = pf.view(B, P, -1)              # (B,P,D)

                # 图像 patch 区域与属性 logits
                region_feats = image_feats[:, 1:, :].float()  # (B, N, D)
                color_logits = self.color_head(region_feats)  # (B, N, Cc)
                item_logits  = self.item_head(region_feats)   # (B, N, Ci)
                pos_logits   = self.pos_head(region_feats)    # (B, N, Cp)

                losses = compute_pair_align_loss(
                    region_feats=region_feats,
                    color_head_logits=color_logits,
                    item_head_logits=item_logits,
                    pos_head_logits=pos_logits,
                    pair_phrase_feats=pair_phrase_feats,
                    pair_mask=pair_mask,
                    pair_triplets={
                        "color_idx": color_idx,
                        "item_idx": item_idx,
                        "pos_idx":  pos_idx,
                    },
                    tau=getattr(self.args, "pair_tau", 0.07),
                    w_color=getattr(self.args, "pair_w_color", 1.0),
                    w_item=getattr(self.args, "pair_w_item", 1.0),
                    w_pos=getattr(self.args, "pair_w_pos", 1.0),
                )
                # 记录损失与指标
                for k, v in losses.items():
                    ret[k] = v * (getattr(self.args, "pair_loss_weight", 1.0) if k.endswith("_loss") else 1.0)
            else:
                # 缺少必要字段则跳过（建议完善数据集返回）
                pass
            if getattr(self.args, 'use_attr_loss', False) or ('attr' in self.current_task):
                if all(x in batch for x in ['phrase_feats', 'phrase_mask', 'phrase_attr_labels']):
                    attr_losses = compute_attribute_loss(
                        phrase_feats=batch['phrase_feats'],
                        phrase_mask=batch['phrase_mask'],
                        phrase_attr_labels=batch['phrase_attr_labels'],
                        region_feats=image_feats[:, 1:, :],
                        region_attr_logits=self.attr_head(image_feats[:, 1:, :]),
                        pos_thresh=getattr(self.args, "attr_pos_thresh", 0.55),
                        tau=getattr(self.args, "attr_tau", 0.07),
                        margin=getattr(self.args, "attr_margin", 0.2),
                        attr_conf_thresh=getattr(self.args, "attr_conf_thresh", 0.5),
                        weight_pos=getattr(self.args, "attr_pos_weight", 5.0),
                        weight_attrneg=getattr(self.args, "attr_neg_weight", 1.0),
                        weight_attrcls=getattr(self.args, "attr_cls_weight", 1.0),
                    )
                    ret.update(attr_losses)
                else:
                    if self.training:
                        print("[Attribute Loss] Batch缺少属性字段, 跳过 attribute_loss 计算")
                if getattr(self.args, 'use_attr_loss', False) or ('attr' in self.current_task):
                    if all(x in batch for x in ['phrase_feats', 'phrase_mask', 'phrase_attr_labels']):
                        attr_losses = compute_attribute_loss(
                            phrase_feats=batch['phrase_feats'],
                            phrase_mask=batch['phrase_mask'],
                            phrase_attr_labels=batch['phrase_attr_labels'],
                            region_feats=image_feats[:, 1:, :],
                            region_attr_logits=self.attr_head(image_feats[:, 1:, :]),
                            pos_thresh=getattr(self.args, "attr_pos_thresh", 0.55),
                            tau=getattr(self.args, "attr_tau", 0.07),
                            margin=getattr(self.args, "attr_margin", 0.2),
                            attr_conf_thresh=getattr(self.args, "attr_conf_thresh", 0.5),
                            weight_pos=getattr(self.args, "attr_pos_weight", 5.0),
                            weight_attrneg=getattr(self.args, "attr_neg_weight", 1.0),
                            weight_attrcls=getattr(self.args, "attr_cls_weight", 1.0),
                        )
                        ret.update(attr_losses)
                    else:
                        if self.training:
                            print("[Attribute Loss] Batch缺少属性字段, 跳过 attribute_loss 计算")

                return ret

def build_model(args, num_classes=11003):
        model = IRRA(args, num_classes)
        if torch.cuda.is_available():
            convert_weights(model)
        return model