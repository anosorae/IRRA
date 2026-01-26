from model import objectives
from .clip_model import Transformer, QuickGELU, LayerNorm, build_CLIP_from_openai_pretrained, convert_weights
import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict

# Attribute-aware loss helper (ensure model/attribute_loss.py exists)
from model.attribute_loss import compute_attribute_loss


class IRRA(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self._set_task()

        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(
            args.pretrain_choice, args.img_size, args.stride_size)
        self.embed_dim = base_cfg['embed_dim']

        self.logit_scale = torch.ones([]) * (1 / args.temperature)

        if 'id' in args.loss_names:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes)
            nn.init.normal_(self.classifier.weight.data, std=0.001)
            nn.init.constant_(self.classifier.bias.data, val=0.0)

        if 'mlm' in args.loss_names:
            self.cross_attn = nn.MultiheadAttention(self.embed_dim,
                                                    self.embed_dim // 64,
                                                    batch_first=True)
            self.cross_modal_transformer = Transformer(width=self.embed_dim,
                                                       layers=args.cmt_depth,
                                                       heads=self.embed_dim // 64)
            scale = self.cross_modal_transformer.width**-0.5

            self.ln_pre_t = LayerNorm(self.embed_dim)
            self.ln_pre_i = LayerNorm(self.embed_dim)
            self.ln_post = LayerNorm(self.embed_dim)

            proj_std = scale * ((2 * self.cross_modal_transformer.layers)**-0.5)
            attn_std = scale
            fc_std = (2 * self.cross_modal_transformer.width)**-0.5
            for block in self.cross_modal_transformer.resblocks:
                nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
                nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
                nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
                nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

            # init cross attn
            nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
            nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)

            self.mlm_head = nn.Sequential(
                OrderedDict([('dense', nn.Linear(self.embed_dim, self.embed_dim)),
                             ('gelu', QuickGELU()),
                             ('ln', LayerNorm(self.embed_dim)),
                             ('fc', nn.Linear(self.embed_dim, args.vocab_size))]))
            # init mlm head
            nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
            nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)

        # Optional attribute classification head (used by attribute-aware loss)
        if getattr(self.args, 'use_attr_loss', False):
            num_attr_classes = getattr(self.args, 'num_attr_classes', 11)
            self.attr_head = nn.Linear(self.embed_dim, num_attr_classes)
            nn.init.normal_(self.attr_head.weight.data, std=0.001)
            nn.init.constant_(self.attr_head.bias.data, val=0.0)

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')]
        print(f'Training Model with {self.current_task} tasks')

    def cross_former(self, q, k, v):
        x = self.cross_attn(
            self.ln_pre_t(q),
            self.ln_pre_i(k),
            self.ln_pre_i(v),
            need_weights=False)[0]
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.cross_modal_transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x)
        return x

    def encode_image(self, image):
        x = self.base_model.encode_image(image)
        return x[:, 0, :].float()
        # return x.float() # for CLIP ResNet visual model

    def encode_text(self, text):
        x = self.base_model.encode_text(text)
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def forward(self, batch):
        """
        Forward returns a dict `ret` containing task losses and metrics.
        To enable attribute-aware loss, ensure:
          - args.use_attr_loss == True (or 'attr' in args.loss_names)
          - Dataset provides in batch:
              'phrase_feats' : Tensor (B, M, D)
              'phrase_mask' : Tensor (B, M)  (bool or 0/1)
              'phrase_attr_labels' : Tensor (B, M) (int labels, -1 for none)
        Note: this implementation reuses `image_feats` computed by base_model(images, caption_ids)
        to avoid duplicate image forward passes.
        """
        ret = dict()

        images = batch['images']
        caption_ids = batch['caption_ids']
        # base_model(images, caption_ids) returns (image_feats, text_feats)
        image_feats, text_feats = self.base_model(images, caption_ids)
        # image_feats: (B, L, D) where index 0 is CLS token
        i_feats = image_feats[:, 0, :].float()
        # i_feats = image_feats.float() # for CLIP ResNet visual model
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

            x = self.mlm_head(x)  # [batch_size, text_len, num_colors]

            scores = x.float().reshape(-1, self.args.vocab_size)
            mlm_labels = batch['mlm_labels'].reshape(-1)
            ret.update({'mlm_loss': objectives.compute_mlm(scores, mlm_labels) * self.args.mlm_loss_weight})

            pred = scores.max(1)[1]
            mlm_label_idx = torch.nonzero(mlm_labels)
            acc = (pred[mlm_label_idx] == mlm_labels[mlm_label_idx]).float().mean()
            ret.update({'mlm_acc': acc})

        # === Attribute-aware loss (optional) ===
        if getattr(self.args, 'use_attr_loss', False) or ('attr' in self.current_task):
            # Expect batch to contain:
            #  - 'phrase_feats': (B, M, D) phrase-level text embeddings (padded to M)
            #  - 'phrase_mask': (B, M) binary mask (1 valid, 0 pad)
            #  - 'phrase_attr_labels': (B, M) int labels for the chosen attribute (-1 means none)
            phrase_feats = batch.get('phrase_feats', None)
            phrase_mask = batch.get('phrase_mask', None)
            phrase_attr_labels = batch.get('phrase_attr_labels', None)

            if phrase_feats is not None and phrase_mask is not None and phrase_attr_labels is not None:
                # reuse already computed image_feats to avoid a second forward pass
                image_tokens = image_feats  # (B, L, D)

                # use patch tokens as region tokens (exclude cls)
                # region_feats: (B, N, D)
                region_feats = image_tokens[:, 1:, :].float()

                # region attribute logits: (B, N, C_attr)
                region_attr_logits = self.attr_head(region_feats)

                # compute attribute-aware losses
                attr_losses = compute_attribute_loss(
                    phrase_feats=phrase_feats,
                    phrase_mask=phrase_mask,
                    phrase_attr_labels=phrase_attr_labels,
                    region_feats=region_feats,
                    region_attr_logits=region_attr_logits,
                    pos_thresh=getattr(self.args, 'attr_pos_thresh', 0.55),
                    tau=getattr(self.args, 'attr_tau', 0.07),
                    margin=getattr(self.args, 'attr_margin', 0.2),
                    attr_conf_thresh=getattr(self.args, 'attr_conf_thresh', 0.6),
                    weight_pos=getattr(self.args, 'attr_pos_weight', 5.0),
                    weight_attrneg=getattr(self.args, 'attr_neg_weight', 1.0),
                    weight_attrcls=getattr(self.args, 'attr_cls_weight', 1.0)
                )
                # Merge returned losses into ret
                for k, v in attr_losses.items():
                    ret.update({k: v})
            else:
                # Required fields missing: skip attribute loss (safe fallback).
                # Recommended: prepare dataset to return the required fields.
                pass

        return ret


def build_model(args, num_classes=11003):
    model = IRRA(args, num_classes)
    # covert model to fp16
    convert_weights(model)
    return model