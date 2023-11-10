# -*- coding: utf-8 -*-

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
import hydra
import math
from omegaconf import DictConfig
import torch
import torch.nn as nn
import torch.optim as optim
from absl import logging
from timm.utils.model_ema import ModelEmaV2
from torch.utils.data import DataLoader
from torchmetrics import Accuracy

from libml.core import App, Conf, DataModule, Module, ModuleConf
from libml.data import build_imagenet_transform
from libml.model.pet import Adapter, Conv2dAdapter, KVLoRA, Prefix, PromptPool, KVLoRAPool, KVVeRAPool
from libml.model.utils import freeze, unfreeze
#from libml.model.backbone.swin import SwinTransformer
#from libml.model.backbone.convnext import ConvNeXt


@dataclass
class MyModuleConf(ModuleConf):
    adapt_blocks: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    pet_cls: str = "LAE-Adapter"  # enum: Adapter, LoRA, Prefix
    pet_kwargs: Dict[str, Any] = field(default_factory=lambda: {})
    num_emas: int = 1
    ema_decay: float = 0.9999
    num_freeze_epochs: int = 3
    eval_only_emas: bool = False
    debug: bool = False


@dataclass
class MyConf(Conf):
    module: MyModuleConf = MyModuleConf()


class MyDataModule(DataModule):
    def train_transform(self):
        return build_imagenet_transform(train=True, norm=False)

    def val_transform(self):
        return build_imagenet_transform(train=False, norm=False)


class MyModule(Module):
    pets: nn.Module  # online pet modules
    pets_emas: nn.ModuleList  # offline pet modules
    original_vit: nn.Module
    train_acc: Accuracy
    loss_fn: nn.Module

    def setup_model(self):
        super().setup_model()

        if self.cfg.pet_cls.startswith('L2D') or self.cfg.pet_cls.startswith('DP'):
            if self.cfg.model.freeze:
                # all parameters are frozen for original vit model
                for p in self.query_function.parameters():
                    p.requires_grad = False

                # freeze args.freeze[blocks, patch_embed, cls_token] parameters
                for n, p in self.model.backbone.named_parameters():
                    if n.startswith(tuple(self.cfg.model.freeze)):
                        p.requires_grad = False
            n_parameters = sum(p.numel() for p in self.model.backbone.parameters() if p.requires_grad)
            logging.info(f'number of params: {n_parameters}')
        else:
            if getattr(self, "pets_emas", None) is None:
                freeze(self.model.backbone)
                self.pets_emas = nn.ModuleList([])
                self.pets = self.create_pets()
                logging.info(f"==> pets:\n{self.pets}")
            elif len(self.pets_emas) < self.cfg.num_emas:
                idx = len(self.pets_emas)
                ema = ModelEmaV2(self.pets, decay=self.cfg.ema_decay)
                self.pets_emas.append(ema)
            self.attach_pets(self.pets)
        self.train_acc = Accuracy().to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()

    def create_pets_swin(self):
        assert self.cfg.pet_cls.endswith("Adapter"), "Not implemented PET"

        blocks = []
        for layer in self.model.backbone.layers:
            blocks += list(layer.blocks.children())

        kwargs = self.cfg.pet_kwargs
        adapters = [
            Adapter(blocks[idx].dim, **kwargs) for idx in self.cfg.adapt_blocks
        ]
        return nn.ModuleList(adapters)

    def create_pets_convnext(self):
        assert self.cfg.pet_cls.endswith("Adapter"), "Not implemented PET"

        n = len(self.cfg.adapt_blocks)
        stages = self.model.backbone.stages
        blocks = [list(stage.blocks.children()) for stage in stages.children()]
        blocks = sum(blocks, [])
        adapters = []
        for idx in self.cfg.adapt_blocks:
            dim = blocks[idx].conv_dw.in_channels
            adapter = Conv2dAdapter(dim, dim, **self.cfg.pet_kwargs)
            adapters.append(adapter)
        return nn.ModuleList(adapters)

    def create_pets_vit(self):
        assert not (self.cfg.pet_cls.startswith('L2D') or self.cfg.pet_cls.startswith('DP')), "Not implemented PET"

        n = len(self.cfg.adapt_blocks)
        embed_dim = self.model.backbone.embed_dim

        kwargs = dict(**self.cfg.pet_kwargs)
        if self.cfg.pet_cls.endswith("Adapter"):
            kwargs["embed_dim"] = embed_dim
            return nn.ModuleList([Adapter(**kwargs) for _ in range(n)])

        if self.cfg.pet_cls.startswith("Pool"):
            kwargs["in_features"] = embed_dim
            kwargs["out_features"] = embed_dim
            kwargs.pop('pull_constraint')
            kwargs.pop('pull_constraint_coeff')
            if isinstance(self.cfg.pet_kwargs.pool_size, int):
                pool_size = [self.cfg.pet_kwargs.pool_size] * n
            elif isinstance(self.cfg.pet_kwargs.pool_size, str):
                #pool_size = [int(x) for x in self.cfg.pet_kwargs.pool_size.split(',')]
                settings= {'dualprompt': [1,1,10,10,10], 'small': [1,3,5,7,10], 'medium': [3,3,5,5,10], 'large': [3,5,10,10,10], 'xlarge': [5,10,15,20,25]}
                pool_size = settings[self.cfg.pet_kwargs.pool_size]
            else:
                pool_size = self.cfg.pet_kwargs.pool_size
            assert len(pool_size) == n
            pets = nn.ModuleList()
            for l in range(n):
                kwargs["pool_size"] = pool_size[l]
                if self.cfg.pet_cls.endswith("LoRA"):
                    pets.append(KVLoRAPool(**kwargs))
                elif self.cfg.pet_cls.endswith("VeRA"):
                    A = torch.zeros((kwargs['rank'], kwargs['in_features'])).to(self.device)
                    B = torch.zeros((kwargs['out_features'], kwargs['rank'])).to(self.device)
                    nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                    nn.init.kaiming_uniform_(B, a=math.sqrt(5))
                    kwargs["A"] = A
                    kwargs["B"] = B
                    pets.append(KVVeRAPool(**kwargs))
                else:
                    raise NotImplementedError
            return pets

        if self.cfg.pet_cls.endswith("LoRA"):
            kwargs["in_features"] = embed_dim
            kwargs["out_features"] = embed_dim
            return nn.ModuleList([KVLoRA(**kwargs) for _ in range(n)])

        kwargs["dim"] = embed_dim
        return nn.ModuleList([Prefix(**kwargs) for i in range(n)])

    def create_pets(self):
        #if isinstance(self.model.backbone, SwinTransformer):
        #    return self.create_pets_swin()

        #if isinstance(self.model.backbone, ConvNeXt):
        #    return self.create_pets_convnext()

        return self.create_pets_vit()

    def attach_pets_swin(self, pets: nn.ModuleList):
        assert self.cfg.pet_cls.endswith("Adapter"), "Not implemented PET"

        blocks = []
        for layer in self.model.backbone.layers:
            blocks += list(layer.blocks.children())

        for i, b in enumerate(self.cfg.adapt_blocks):
            blocks[b].attach_adapter(attn=pets[i])

    def attach_pets_convnext(self, pets: nn.ModuleList):
        assert self.cfg.pet_cls.endswith("Adapter"), "Not implemented PET"

        n = len(self.cfg.adapt_blocks)
        stages = self.model.backbone.stages
        blocks = [
            [(idx, stage) for idx, _ in enumerate(stage.blocks.children())]
            for stage in stages.children()
        ]
        blocks = sum(blocks, [])
        for i, b in enumerate(self.cfg.adapt_blocks):
            idx, stage = blocks[b]
            stage.attach_adapter(**{f"blocks.{idx}": pets[i]})

    def attach_pets_vit(self, pets: nn.ModuleList):
        assert not (self.cfg.pet_cls.startswith('L2D') or self.cfg.pet_cls.startswith('DP')), "Not implemented PET"

        if self.cfg.pet_cls.endswith("Adapter"):
            for i, b in enumerate(self.cfg.adapt_blocks):
                self.model.backbone.blocks[b].attach_adapter(attn=pets[i])
            return

        if self.cfg.pet_cls.endswith("LoRA") or self.cfg.pet_cls.endswith("VeRA"):
            for i, b in enumerate(self.cfg.adapt_blocks):
                self.model.backbone.blocks[b].attn.attach_adapter(qkv=pets[i])
            return

        for i, b in enumerate(self.cfg.adapt_blocks):
            self.model.backbone.blocks[b].attn.attach_prefix(pets[i])

    def attach_pets(self, pets: nn.ModuleList):
        #if isinstance(self.model.backbone, SwinTransformer):
        #    return self.attach_pets_swin(pets)

        #if isinstance(self.model.backbone, ConvNeXt):
        #    return self.attach_pets_convnext(pets)

        return self.attach_pets_vit(pets)

    def filter_state_dict(self, state_dict):
        ps = ("model_wrap.", "model.backbone.")
        return {k: v for k, v in state_dict.items() if not k.startswith(ps)}

    def forward(self, input):
        return super().forward(input)

    def pre_train_epoch(self):
        self.train_acc.reset()

        if self.current_task == 0 or self.cfg.num_freeze_epochs < 1:
            return

        if not (self.cfg.pet_cls.startswith('L2D') or self.cfg.pet_cls.startswith('DP')):
            if self.current_epoch == 0:
                freeze(self.pets)
                logging.info("===> Freeze pets")

            if self.current_epoch == self.cfg.num_freeze_epochs:
                unfreeze(self.pets)
                logging.info("===> Unfreeze pets")

    def train_step(
        self, batch, batch_idx
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.cfg.pet_cls == 'GDumb':
            num_old_classes = 0
        else:
            num_old_classes = self.datamodule.num_old_classes
        if self.cfg.pet_cls.startswith("L2P") or self.cfg.pet_cls.startswith("DP"):
            with torch.no_grad():
                if self.query_function is not None:
                    output = self.query_function(batch[0])
                    cls_features = output['pre_logits']
                else:
                    cls_features = None
            output = self((batch[0], cls_features))
            logits = output['logits']
        else:
            output = None
            if self.cfg.model.head == "KMeansHead":
                logits = self((batch[0], batch[1]))
            else:
                logits = self(batch[0])
        self.train_acc.update(logits, batch[1])
        logits = logits[:, num_old_classes:]
        target = batch[1] - num_old_classes
        loss = self.loss_fn(logits, target)
        if not self.cfg.pet_cls.startswith("LAE") and self.cfg.pet_kwargs.pull_constraint:
            if isinstance(output, dict):
                loss = loss - self.cfg.pet_kwargs.pull_constraint_coeff * output['reduce_sim']
            else:
                reduce_sim = 0
                for pet in self.pets:
                    reduce_sim += pet.reduce_sim
                loss = loss - self.cfg.pet_kwargs.pull_constraint_coeff * reduce_sim.to(loss.device)
        loss_dict = {"loss": loss, "acc": self.train_acc.compute() * 100}
        return loss, loss_dict

    def post_train_step(self):
        if not (self.cfg.pet_cls.startswith('L2D') or self.cfg.pet_cls.startswith('DP')):
            for idx, ema in enumerate(reversed(self.pets_emas)):
                if idx == 0:  # the last one
                    ema.update(self.pets)
                else:
                    ema.update(self.pets_emas[idx - 1])

    def eval_epoch(self, loader):
        task_ranges = []
        n_tasks = self.current_task + 1
        for t in range(n_tasks):
            s = task_ranges[-1][-1] + 1 if task_ranges else 0
            e = s + self.datamodule.num_classes_of(t)
            task_ranges.append(list(range(s, e)))

        pred_on, pred_off, pred_ens, gts = [], [], [], []
        for _, batch in enumerate(loader):
            input, target = batch[:2]
            if self.cfg.pet_cls.startswith('Pool'):
                for pet in self.pets:
                    pet.current_task = batch[2]
            if self.cfg.pet_cls.startswith("L2P") or self.cfg.pet_cls.startswith("DP"):
                if self.query_function is not None:
                    output = self.query_function(batch[0])
                    cls_features = output['pre_logits']
                else:
                    cls_features = None
                output = self((input, cls_features))
                output = output['logits']
                pred_on.append(output.argmax(dim=1))
                pred_off.append(output.argmax(dim=1))
            else:
                output, bs = self(input), input.shape[0]
                pred_on.append(output.argmax(dim=1))
                output_emas = [output.softmax(dim=1)]
                for ema in self.pets_emas:
                    self.attach_pets(ema.module)
                    output_emas.append(self(input).softmax(dim=1))

                for oe in output_emas[1:]:
                    pred_off.append(oe.argmax(dim=1))
                    break

                if self.cfg.eval_only_emas and len(output_emas) > 1:
                    output_emas = output_emas[1:]
                self.attach_pets(self.pets)
                output = torch.stack(output_emas, dim=-1).max(dim=-1)[0]

            self.val_acc.update(output, target)
            for t in batch[2].long().unique().tolist():
                sel = batch[2] == t
                self.val_task_accs[t].update(output[sel], target[sel])
                t_range = task_ranges[t]
                output_local = output[sel][:, t_range]
                target_local = target[sel] - t_range[0]
                self.val_task_local_accs[t].update(output_local, target_local)

            pred_ens.append(output.argmax(dim=1))
            gts.append(target)
        return pred_on, pred_off, pred_ens, gts

    def post_eval_epoch(self, result):
        super().post_eval_epoch()
        if self.current_task == 0 or not self.cfg.debug:
            return

        pred_on, pred_off, pred_ens, gts = result
        pred_on = torch.cat(pred_on)
        pred_off = torch.cat(pred_off) if len(pred_off) else pred_on[:0]
        pred_ens = torch.cat(pred_ens)
        gts = torch.cat(gts)
        #torch.save(pred_on, f=f"{self.trainer.ckpt_dir}/pred_on.pt")
        #torch.save(pred_off, f=f"{self.trainer.ckpt_dir}/pred_off.pt")
        #torch.save(pred_ens, f=f"{self.trainer.ckpt_dir}/pred_ens.pt")
        #torch.save(gts, f=f"{self.trainer.ckpt_dir}/gts.pt")

    def configure_optimizer(self, *_):
        if self.cfg.pet_cls in ["L2P", "DP"]:
            return super().configure_optimizer(self.model.head, self.model.backbone)
        elif self.cfg.model.head == "KMeansHead" and self.cfg.pet_cls == "GDumb":
            return super().configure_optimizer(self.model.backbone)
        else:
            return super().configure_optimizer(self.model.head, self.pets)


@hydra.main(version_base=None, config_path='config/experiments/')
def main(cfg: DictConfig):
    kwargs = dict(
        config=cfg, datamodule_cls=MyDataModule, module_cls=MyModule, config_cls=MyConf
    )
    App(**kwargs).run()


if __name__ == "__main__":
    main()
