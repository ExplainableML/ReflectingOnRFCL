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
from info_nce import InfoNCE

from libml.core import App, Conf, DataModule, Module, ModuleConf
from libml.data import build_imagenet_transform
from libml.model.pet import Adapter, Conv2dAdapter, KVLoRA, Prefix, PromptPool, KVLoRAPool, KVVeRAPool, Prompt
from libml.model.utils import freeze, unfreeze, get_knn_acc, get_cifar100_mapping, BarlowTwins



# from libml.model.backbone.swin import SwinTransformer
# from libml.model.backbone.convnext import ConvNeXt


@dataclass
class MyModuleConf(ModuleConf):
    adapt_blocks: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    pet_cls: str = "LAE-Adapter"  # enum: Adapter, LoRA, Prefix
    pet_kwargs: Dict[str, Any] = field(default_factory=lambda: {})
    query_pet_cls: str = None
    query_pet_kwargs: Dict[str, Any] = field(default_factory=lambda: {})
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

        if self.cfg.pet_cls.startswith('L2P') or self.cfg.pet_cls.startswith('DP') or self.cfg.pet_cls == 'LLS':
            if self.cfg.model.freeze:
                if self.query_function is not None:
                    # all parameters are frozen for original vit model
                    for p in self.query_function.parameters():
                        p.requires_grad = False

                # freeze args.freeze[blocks, patch_embed, cls_token] parameters
                for n, p in self.model.backbone.named_parameters():
                    if n.startswith(tuple(self.cfg.model.freeze)):
                        p.requires_grad = False
            n_parameters = sum(p.numel() for p in self.model.backbone.parameters() if p.requires_grad)
            logging.info(f'number of params: {n_parameters}')
        elif self.cfg.pet_cls.startswith('LAE'):
            if getattr(self, "pets_emas", None) is None:
                freeze(self.model.backbone)
                self.pets_emas = nn.ModuleList([])
                self.pets = self.create_pets_vit(self.cfg.pet_cls, self.cfg.pet_kwargs)
                logging.info(f"==> pets:\n{self.pets}")
            elif len(self.pets_emas) < self.cfg.num_emas:
                idx = len(self.pets_emas)
                ema = ModelEmaV2(self.pets, decay=self.cfg.ema_decay)
                self.pets_emas.append(ema)
            self.attach_pets(self.pets)
            if getattr(self, 'query_function', None) is not None and \
                    self.cfg.model.query.endswith('lae') and \
                    self.cfg.model.query_kwargs.adapt_query:
                self.query_pets = self.create_pets_vit(self.cfg.query_pet_cls, self.cfg.query_pet_kwargs)
                self.attach_pets(self.query_pets, to='query')
        elif self.cfg.pet_cls == 'LLS':
            n_parameters = sum(p.numel() for p in self.model.backbone.parameters() if p.requires_grad)
            logging.info(f'number of prompt params: {n_parameters}')
            n_parameters = sum(p.numel() for p in self.model.head.parameters() if p.requires_grad)
            logging.info(f'number of head params: {n_parameters}')
        self.train_acc = Accuracy().to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()
        if self.cfg.model.adapt_query:
            if self.cfg.model.query_train_kwargs.loss == 'info_nce':
                self.query_loss_fn = InfoNCE(negative_mode='paired')
                self.query_transforms = build_imagenet_transform(train=True, query=True)
            elif self.cfg.model.query_train_kwargs.loss == 'barlow_twins':
                self.query_loss_fn = BarlowTwins()
                self.query_transforms = build_imagenet_transform(train=True, query=True)
            else:
                raise NotImplementedError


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

    @property
    def create_pets_vit(self, pet_cls, pet_kwargs):
        assert not (pet_cls.startswith('L2P') or pet_cls.startswith('DP')), "Not implemented PET"

        n = len(self.cfg.adapt_blocks)
        embed_dim = self.model.backbone.embed_dim

        kwargs = dict(**pet_kwargs)
        if pet_cls.endswith("Adapter"):
            kwargs["embed_dim"] = embed_dim
            kwargs.pop('embed_key')
            return nn.ModuleList([Adapter(**kwargs) for _ in range(n)])

        if pet_cls.startswith("Prompt"):
            assert n == 1, "Only one prompt is supported"
            kwargs.pop('embed_key')
            return nn.ModuleList([Prompt(**kwargs)])

        if pet_cls.startswith("Pool"):
            kwargs["in_features"] = embed_dim
            kwargs["out_features"] = embed_dim
            kwargs.pop('pull_constraint')
            kwargs.pop('pull_constraint_coeff')
            kwargs.pop('push_constraint')
            kwargs.pop('push_constraint_coeff')
            if isinstance(pet_kwargs.pool_size, int):
                pool_size = [pet_kwargs.pool_size] * n
            else:
                pool_size = pet_kwargs.pool_size
            assert len(pool_size) == n
            pets = nn.ModuleList()
            for l in range(n):
                kwargs["pool_size"] = pool_size[l]
                if pet_cls.endswith("LoRA"):
                    pets.append(KVLoRAPool(**kwargs))
                elif pet_cls.endswith("VeRA"):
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

        if pet_cls.endswith("LoRA"):
            kwargs["in_features"] = embed_dim
            kwargs["out_features"] = embed_dim
            kwargs.pop('embed_key')
            return nn.ModuleList([KVLoRA(**kwargs) for _ in range(n)])

        kwargs["dim"] = embed_dim
        kwargs.pop('embed_key')
        return nn.ModuleList([Prefix(**kwargs) for i in range(n)])

    def create_pets(self):
        # if isinstance(self.model.backbone, SwinTransformer):
        #    return self.create_pets_swin()

        # if isinstance(self.model.backbone, ConvNeXt):
        #    return self.create_pets_convnext()

        return self.create_pets_vit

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

    def attach_pets_vit(self, pets: nn.ModuleList, to):
        assert not (self.cfg.pet_cls.startswith('L2P') or self.cfg.pet_cls.startswith('DP')), "Not implemented PET"

        if self.cfg.pet_cls.endswith("Adapter"):
            for i, b in enumerate(self.cfg.adapt_blocks):
                if to == 'model':
                    self.model.backbone.blocks[b].attn.attach_adapter(attn=pets[i])
                elif to == 'query':
                    self.query_function.backbone.blocks[b].attach_adapter(attn=pets[i])
                else:
                    raise NotImplementedError
            return

        if self.cfg.pet_cls.endswith("LoRA") or self.cfg.pet_cls.endswith("VeRA"):
            for i, b in enumerate(self.cfg.adapt_blocks):
                if to == 'model':
                    self.model.backbone.blocks[b].attn.attach_adapter(qkv=pets[i])
                elif to == 'query':
                    self.query_function.backbone.blocks[b].attach_adapter(qkv=pets[i])
                else:
                    raise NotImplementedError
            return

        if self.cfg.pet_cls.startswith("Prompt"):
            for pet in self.pets:
                if to == 'model':
                    self.model.backbone.attach_prompt(pet)
                elif to == 'query':
                    self.query_function.backbone.attach_prompt(pet)
                else:
                    raise NotImplementedError

        for i, b in enumerate(self.cfg.adapt_blocks):
            if to == 'model':
                self.model.backbone.blocks[b].attn.attach_prefix(pets[i])
            elif to == 'query':
                self.query_function.backbone.blocks[b].attach_prefix(pets[i])
            else:
                raise NotImplementedError

    def attach_pets(self, pets: nn.ModuleList, to='model'):
        # if isinstance(self.model.backbone, SwinTransformer):
        #    return self.attach_pets_swin(pets)

        # if isinstance(self.model.backbone, ConvNeXt):
        #    return self.attach_pets_convnext(pets)

        return self.attach_pets_vit(pets, to=to)

    def filter_state_dict(self, state_dict):
        ps = ("model_wrap.", "model.backbone.")
        return {k: v for k, v in state_dict.items() if not k.startswith(ps)}

    def forward(self, input):
        return super().forward(input)

    def pre_train_epoch(self):
        self.train_acc.reset()

        if self.cfg.adapt_tasks != 'all' and self.current_task not in self.cfg.adapt_tasks:
            if hasattr(self.model.backbone, 'prompt'):
                freeze(self.model.backbone.prompt)
            else:
                freeze(self.pets)
            logging.info("===> Freeze pets for task {}".format(self.current_task))
            return

        if self.cfg.pet_cls == 'LLS':
            if self.current_epoch == 0 and self.cfg.num_freeze_epochs > 0:
                for prompt in self.model.backbone.prompt.prompt_pool:
                    prompt.requires_grad_(False)
                logging.info("===> Freeze pets")
            elif self.current_epoch == self.cfg.num_freeze_epochs:
                if self.cfg.model.backbone_kwargs.lls_freeze:
                    self.model.backbone.prompt.prompt_pool[-1].requires_grad_(True)
                else:
                    for prompt in self.model.backbone.prompt.prompt_pool:
                        prompt.requires_grad_(True)
                logging.info("===> Unfreeze pets")
            return

        if (not self.cfg.freeze_first_task and self.current_task == 0) or self.cfg.num_freeze_epochs < 1:
            return

        if self.current_epoch == 0:
            if self.cfg.pet_cls.startswith('L2P') or self.cfg.pet_cls.startswith('DP'):
                freeze(self.model.backbone.prompt)
            else:
                freeze(self.pets)
            logging.info("===> Freeze pets")

        if self.current_epoch == self.cfg.num_freeze_epochs:
            if self.cfg.pet_cls.startswith('Pool') and self.cfg.pet_kwargs.embed_key == 'oracle':
                unfreeze(self.pets[self.current_task])
            if self.cfg.pet_cls.startswith('L2P') or self.cfg.pet_cls.startswith('DP'):
                unfreeze(self.model.backbone.prompt)
            else:
                unfreeze(self.pets)
            logging.info("===> Unfreeze pets")

    def train_query_step(self, batch, batch_idx):
        output = self.query_function(batch[0])
        pos_samples = self.query_transforms(batch[0])
        pos_output = self.query_function(pos_samples)
        if self.cfg.model.query.endswith('l2p'):
            features = output['x']
            pos = pos_output['x']
        else:
            features = output
            pos = pos_output

        if self.cfg.model.query_train_kwargs.embedding_key == 'cls':
            features = features[:, 0, :]
            pos = pos[:, 0, :]
        elif self.cfg.model.query_train_kwargs.embedding_key == 'mean':
            features = features.mean(dim=1)
            pos = pos.mean(dim=1)
        elif self.cfg.model.query_train_kwargs.embedding_key == 'max':
            features = features.max(dim=1)[0]
            pos = pos.max(dim=1)[0]
        else:
            raise NotImplementedError

        if self.cfg.model.query_train_kwargs.loss == 'info_nce':
            neg_idx = {}
            for c in torch.unique(batch[1]):
                neg_idx[c.item()] = (batch[1] != c).nonzero().squeeze(dim=-1)
            query = features
            neg = torch.cat([features[neg_idx[l.item()]][:5].unsqueeze(0) for l in batch[1]], dim=0)

            loss = self.query_loss_fn(query, pos, neg)
        else:
            loss = self.query_loss_fn(features, pos)
        return loss

    def eval_query_epoch(self, loader):
        features, labels = [], []
        for batch in loader:
            output = self.query_function(batch[0])
            if self.cfg.model.query.endswith('l2p'):
                features.append(output['x'].cpu())
            else:
                features.append(output.cpu())
            labels.append(batch[1].cpu())
        cls_feature = torch.cat(features, dim=0)[:, 0, :]
        labels = torch.cat(labels, dim=0)

        fine_acc, coarse_acc = get_knn_acc(cls_feature, labels, k=25)
        return fine_acc, coarse_acc

    def train_step(
            self, batch, batch_idx
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.cfg.pet_cls == 'GDumb' or self.datamodule.memory is not None:
            num_old_classes = 0
        else:
            num_old_classes = self.datamodule.num_old_classes
        if self.cfg.pet_cls.startswith("L2P") or self.cfg.pet_cls.startswith("DP"):
            if self.cfg.model.backbone_kwargs.embedding_key == 'oracle':
                self.model.backbone.prompt.current_labels = batch[1]
            with torch.no_grad():
                if self.query_function is not None:
                    output = self.query_function(batch[0])
                    cls_features = output['pre_logits']
                else:
                    cls_features = None
            output = self((batch[0], cls_features))
            logits = output['logits']
        elif self.cfg.pet_cls == 'LLS':
            if self.cfg.model.backbone_kwargs.embedding_key.endswith('oracle') or self.cfg.model.backbone_kwargs.embedding_key.startswith('masked'):
                self.model.backbone.prompt.current_labels = batch[1]
            output = self(batch[0])
            logits = output['logits']
        else:
            if self.cfg.pet_kwargs.embed_key == "cls":
                cls_features = self.query_function(batch[0])
                for pet in self.pets:
                    pet.cls_features = cls_features
            output = None
            if self.cfg.pet_cls.startswith('Pool'):  # and self.cfg.pet_kwargs.embed_key.endswith('labels'):
                for pet in self.pets:
                    pet.current_labels = batch[1]
            if self.cfg.model.head == "KMeansHead":
                logits = self((batch[0], batch[1]))
            else:
                logits = self(batch[0])
        self.train_acc.update(logits, batch[1])
        logits = logits[:, num_old_classes:]
        target = batch[1] - num_old_classes
        if num_old_classes == 0 and False:
            batch_size, num_classes = logits.size()
            task_indices = batch[1] // self.datamodule.cfg.num_increment_classes
            start_class_indices = task_indices * self.datamodule.cfg.num_increment_classes
            start_class_indices_list = start_class_indices.tolist()
            for i in range(batch_size):
                logits[i, :start_class_indices_list[i]] = float("-inf")

        loss = self.loss_fn(logits, target)
        if not (self.cfg.pet_cls.startswith("LAE") or self.cfg.pet_cls.startswith(
                "Prompt")) and self.cfg.pet_kwargs.pull_constraint:
            if isinstance(output, dict):
                loss = loss - self.cfg.pet_kwargs.pull_constraint_coeff * output['reduce_sim']
            else:
                p_sim, n_sim = 0, 0
                for pet in self.pets:
                    p_sim += pet.reduce_sim
                    n_sim += pet.reduce_nkey_sim
                loss = loss - self.cfg.pet_kwargs.pull_constraint_coeff * p_sim.to(loss.device)
                if self.cfg.pet_kwargs.push_constraint:
                    loss = loss + self.cfg.pet_kwargs.push_constraint_coeff * n_sim.to(loss.device)
        if self.cfg.pet_cls.startswith("L2P") and self.cfg.pet_kwargs.embed_key == 'generate':
            prompts = output['prompted_embedding'][:, 1:output['total_prompt_len'] + 1, :].mean(dim=1)
            neg_sim = []
            pos_sim = []
            for c in torch.unique(target):
                pos = prompts[target == c]
                neg = prompts[target != c]
                pos = pos / pos.norm(dim=-1, keepdim=True)
                neg = neg / neg.norm(dim=-1, keepdim=True)
                neg_sim.append(torch.mm(pos, neg.t()).mean().unsqueeze(0))
                pos_sim.append(torch.mm(pos, pos.t()).mean().unsqueeze(0))
            neg_sim = torch.cat(neg_sim, dim=0)
            pos_sim = torch.cat(pos_sim, dim=0)
            loss = loss + self.cfg.pet_kwargs.push_constraint_coeff * neg_sim.mean() \
                   - self.cfg.pet_kwargs.pull_constraint_coeff * pos_sim.mean()
        loss_dict = {"loss": loss, "acc": self.train_acc.compute() * 100}
        return loss, loss_dict

    def post_train_step(self):
        if not (self.cfg.pet_cls.startswith('L2P') or self.cfg.pet_cls.startswith('DP') or
                self.cfg.pet_cls.startswith('LLS') or self.cfg.pet_cls == 'None'):
            for idx, ema in enumerate(reversed(self.pets_emas)):
                if idx == 0:  # the last one
                    ema.update(self.pets)
                else:
                    ema.update(self.pets_emas[idx - 1])

    def eval_epoch(self, loader):
        task_ranges = []
        n_tasks = min(self.current_task + 1, self.datamodule.cfg.num_classes//self.datamodule.cfg.num_increment_classes)
        for t in range(n_tasks):
            s = task_ranges[-1][-1] + 1 if task_ranges else 0
            e = s + self.datamodule.num_classes_of(t)
            task_ranges.append(list(range(s, e)))

        pred_on, pred_off, pred_ens, gts = [], [], [], []
        prompts, labels, sim = [], [], []
        for _, batch in enumerate(loader):
            # if self.cfg.debug and _ > 1:
            #    break
            input, target = batch[:2]
            if self.cfg.pet_cls.startswith('Pool'):
                for pet in self.pets:
                    pet.current_task = batch[2]
                if self.cfg.pet_cls.startswith('Pool'):  # and self.cfg.pet_kwargs.embed_key == 'coarse':
                    for pet in self.pets:
                        pet.current_labels = batch[1]
                    if self.pets_emas is not None:
                        for pet_ema in self.pets_emas:
                            for pet in pet_ema.module:
                                pet.current_labels = batch[1]
            if self.cfg.pet_cls.startswith("L2P") or self.cfg.pet_cls.startswith("DP"):
                if self.cfg.model.backbone_kwargs.embedding_key == 'oracle':
                    self.model.backbone.prompt.current_labels = batch[1]
                if self.query_function is not None:
                    output = self.query_function(batch[0])
                    cls_features = output['pre_logits']
                else:
                    cls_features = None
                output = self((input, cls_features))
                prompts.append(output['prompted_embedding'][:, 1:output['total_prompt_len'] + 1, :].to('cpu'))
                labels.append(batch[1].to('cpu'))
                output = output['logits']
                pred_on.append(output.argmax(dim=1))
                pred_off.append(output.argmax(dim=1))
            elif self.cfg.pet_cls == "LLS":
                if self.cfg.model.backbone_kwargs.embedding_key.endswith('oracle') or self.cfg.model.backbone_kwargs.embedding_key.startswith('masked'):
                    self.model.backbone.prompt.current_labels = batch[1]
                output = self(input)
                labels.append(batch[1].to('cpu'))
                sim.append(output['sim'].to('cpu'))
                output = output['logits']
                pred_on.append(output.argmax(dim=1))
                pred_off.append(output.argmax(dim=1))
            else:
                if self.cfg.pet_kwargs.embed_key == "cls":
                    cls_features = self.query_function(batch[0])
                    for pet in self.pets:
                        pet.cls_features = cls_features
                output, bs = self(input), input.shape[0]
                pred_on.append(output.argmax(dim=1))
                output_emas = [output.softmax(dim=1)]
                if hasattr(self, 'pets_emas'):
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
        pred_on = torch.cat(pred_on)
        labels = torch.cat(labels) if len(labels) else None
        prompts = torch.cat(prompts) if len(prompts) else None
        if self.cfg.pet_cls == 'LLS':
            prompt_pool = self.model.backbone.prompt.prompt_pool
            prompts = torch.cat([param for param in prompt_pool], dim=1)
        sim = torch.cat(sim) if len(sim) else None
        return pred_on, pred_off, pred_ens, gts, sim, prompts, labels

    def post_eval_epoch(self, result):
        super().post_eval_epoch()
        if self.cfg.pet_cls.startswith('Pool'):
            for pet in self.pets:
                pet.log_key_stats = False
                pet.mode = 'train'
        if self.cfg.pet_cls == "L2P" and self.cfg.model.backbone_kwargs.prompt_pool == 'flex':
            self.model.backbone.prompt.mode_train = True
        if self.current_task == 0 or not self.cfg.debug:
            return

        # pred_on, pred_off, pred_ens, gts, prompts, labels = result
        # pred_on = torch.cat(pred_on)
        # pred_off = torch.cat(pred_off) if len(pred_off) else pred_on[:0]
        # pred_ens = torch.cat(pred_ens)
        # gts = torch.cat(gts)
        # torch.save(pred_on, f=f"{self.trainer.ckpt_dir}/pred_on.pt")
        # torch.save(pred_off, f=f"{self.trainer.ckpt_dir}/pred_off.pt")
        # torch.save(pred_ens, f=f"{self.trainer.ckpt_dir}/pred_ens.pt")
        # torch.save(gts, f=f"{self.trainer.ckpt_dir}/gts.pt")

    def configure_optimizer(self, *_, query=False):
        if query:
            if self.cfg.model.query.endswith('l2p'):
                return super().configure_optimizer(self.query_function)
            else:
                return super().configure_optimizer(self.query_pets)
        if self.cfg.pet_cls in ["L2P", "DP", "LLS"]:
            return super().configure_optimizer(self.model.head, self.model.backbone)
        elif self.cfg.model.head == "KMeansHead" and self.cfg.pet_cls == "GDumb":
            return super().configure_optimizer(self.model.backbone)
        elif self.cfg.pet_cls == 'None':
            return super().configure_optimizer(self.model.head)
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
