# -*- coding: utf-8 -*-

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch.nn as nn

from timm.models import vision_transformer as vit

from .avg_token import AvgToken
from .backbone import vit_lae, vit_dp, vit_lls, vit_l2p
from .head.dynamic_simple import DynamicSimpleHead
from .head.kmeans import KMeansHead
from .utils import freeze, unfreeze


_BACKBONE = {
    "ViT-B_16_lae": vit_lae.vit_b16_in21k,
    "ViT-B_16_l2p": vit_l2p.vit_base_patch16_224_in21k,
    "ViT-B_16_dp": vit_dp.vit_base_patch16_224_in21k,
    "ViT-B_16_lls": vit_lls.vit_base_patch16_224_in21k,
    "ViT-B_16_ft": vit_l2p.vit_base_patch16_224_in21k
}


@dataclass
class ModelConf:
    backbone: str = "ViT-B_16_lae"
    head: str = "DynamicSimpleHead"
    backbone_kwargs: Dict[str, Any] = field(default_factory=lambda: {})
    head_kwargs: Dict[str, Any] = field(default_factory=lambda: {})
    freeze: List[str] = field(default_factory=lambda: ["blocks", "patch_embed", "cls_token", "norm", "pos_embed"])


class Model(nn.Module):
    backbone: nn.Module
    head: nn.Module

    def __init__(self, cfg: ModelConf, query=False):
        super().__init__()

        self.cfg = cfg
        self.model_name = cfg.backbone if not query else cfg.query
        self.model_kwargs = cfg.backbone_kwargs if not query else cfg.query_kwargs
        self.setup(query)

    def setup(self, query):
        self.backbone = self.create_backbone()
        if not query:
            self.head = self.create_head()
        else:
            self.head = nn.Identity()

    def forward(self, *args, **kwargs):
        out = self.backbone(*args, **kwargs)
        if self.cfg.head == "KMeansHead":
            out = self.head(out, *args)
        elif self.model_name.endswith("l2p") or self.model_name.endswith("dp") or self.model_name.endswith("lls"):
            out['logits'] = self.head(out['x'])
        else:
            out = self.head(out)
        return out

    def create_backbone(self):
        if self.model_name in _BACKBONE:
            return _BACKBONE[self.model_name](**self.model_kwargs)

        if self.model_name.startswith("vit_"):
            if self.model_name.endswith("l2p"):
                module, fn_name = vit_l2p, self.model_name
            elif self.model_name.endswith("dp"):
                module, fn_name = vit_dp, self.model_name
            elif self.model_name.endswith("lae"):
                module, fn_name = vit_lae, self.model_name
            else:
                raise KeyError(f"Unknown backbone {self.model_name}")
        else:
            raise KeyError(f"Unknown backbone {self.model_name}")

        if not hasattr(module, fn_name):
            raise KeyError(f"Unknown backbone {self.model_name}")

        return getattr(module, fn_name)(**self.model_kwargs)

    def create_head(self):
        assert self.backbone is not None, "Create backbone first"

        #if not self.cfg.backbone.endswith("lae"):
        #    return nn.Identity()

        kwargs = dict(**self.cfg.head_kwargs)
        kwargs["num_features"] = self.backbone.num_features
        backbone = self.cfg.backbone.lower()
        if backbone.startswith("vit"):
            start = kwargs.pop("pool_start", 0)
            end = kwargs.pop("pool_end", 1)
            kwargs["pool"] = AvgToken(start=start, end=end)
        elif backbone.startswith("swin"):
            start = kwargs.pop("pool_start", 0)
            end = kwargs.pop("pool_end", -1)
            kwargs["pool"] = AvgToken(start=start, end=end)

        if self.cfg.head == "KMeansHead":
            return KMeansHead(**kwargs)
        else:
            return DynamicSimpleHead(**kwargs)

    def freeze(self, *submodules: List[str]):
        return freeze(self, *submodules)

    def unfreeze(self, *submodules: List[str]):
        return unfreeze(self, *submodules)

    def clone(self, freeze: bool = False):
        model = deepcopy(self)
        if freeze:
            model.freeze()
        return model
