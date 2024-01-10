# -*- coding: utf-8 -*-

import gc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Tuple, Union

import timm
import torch
import torch.nn as nn
import numpy as np
import wandb
import copy
from absl import logging
from omegaconf import DictConfig
from omegaconf import OmegaConf as oc
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler as LRScheduler
from torch.utils.data import DataLoader
from torchinfo import summary
from torchmetrics import Accuracy
from collections import Counter

from ..model import Model, ModelConf
from ..optim import (
    OptimizerConf,
    SchedulerConf,
    create_optimizer,
    create_scheduler,
)
from ..model.utils import freeze, unfreeze, get_cifar100_mapping, calculate_lls_stats
from ..utils.tensorboard import TensorboardWriter
from .abc import DataModuleABC, ModuleABC, TrainerABC


@dataclass
class ModuleConf:
    current_epoch: int = 0
    num_epochs: int = 5
    model: ModelConf = ModelConf()
    optimizer: OptimizerConf = OptimizerConf()
    scheduler: SchedulerConf = SchedulerConf()
    schedule_unit: str = "none"  # enum epoch, step
    clip_grad_norm: float = 0.0
    clip_grad_value: float = 0.0
    accumulate_grad: int = 1
    eval_every_n_epoch: int = 1
    log_every_n_step: int = 10
    summary_depth: int = 5
    debug: bool = False


class Module(ModuleABC):
    model: nn.Module
    query_function: nn.Module
    model_wrap: Union[nn.Module, DistributedDataParallel]
    train_loader: DataLoader
    val_loader: DataLoader
    val_acc: Accuracy
    val_task_accs: nn.ModuleList
    val_task_local_accs: nn.ModuleList

    def __init__(self, cfg: ModuleConf):
        super().__init__()
        self.cfg = cfg
        self.model = None
        self.query_function = None

    def setup(self):
        self.setup_loader()
        self.setup_model()
        optimizer, self.scheduler = self.configure_optimizer()
        self.model_wrap, self.optimizer = self.wrap(self.model, optimizer)
        if self.cfg.model.adapt_query:
            query_optimizer, self.query_scheduler = self.configure_optimizer(query=True)
            self.query_function_wrap, self.query_optimizer = self.wrap(self.query_function, query_optimizer)

        #logging.info(f"==> model overview:\n{self.model}")

        if self.cfg.summary_depth < 0 or not self.cfg.pet_cls.startswith('LAE'):
            return

        input_size = next(iter(self.val_loader))[0][:1].shape
        with self.no_wrap():
            kwargs = dict(row_settings=("var_names",), verbose=0)
            kwargs["depth"] = self.cfg.summary_depth
            model_summary = summary(self, input_size, **kwargs)
        logging.info(f"==> model summary:\n{model_summary}\n")

    def setup_loader(self):
        torch.cuda.empty_cache()
        self.train_loader = self.datamodule.train_dataloader()
        self.val_loader = self.datamodule.val_dataloader()
        gc.collect()

    def setup_model(self):
        if self.model is None:
            if self.cfg.pet_cls.startswith('L2P') or self.cfg.pet_cls.startswith('DP') or self.cfg.pet_kwargs.embed_key == "cls":
                if self.cfg.model.backbone_kwargs.prompt_pool != 'flex' and self.cfg.model.backbone_kwargs.prompt_pool:
                    if not self.cfg.model.query.endswith('ft'):
                        self.query_function = Model(self.cfg.model, query=True)
                    else:
                        self.query_function = Model(self.cfg.model, query=True)
                        #self.query_function = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=100)
                        self.query_function.backbone.head = torch.nn.Linear(768, 100)
                        if self.cfg.model.query.endswith('ft'):
                            fine_tune_checkpoint = torch.load('data/cifar100/cifar100_finetune.pt', map_location=torch.device('cpu'))
                            fine_tune_checkpoint = {k.replace('module.', 'backbone.'): v for k, v in fine_tune_checkpoint.items()}
                            self.query_function.load_state_dict(fine_tune_checkpoint)
                            logging.info(f"==> load fine tuned query function")
                    self.query_function.to(self.device).eval()
                    logging.info(f"==> query overview:\n{self.model}")
            self.model = Model(self.cfg.model)
            # if self.cfg.pet_cls.startswith('LAE'):
            for task_id in range(self.current_task):
                self.model.head.append(self.datamodule.num_classes_of(task_id))

        if self.cfg.pet_cls == 'LLS':
            self.model.backbone.setup_task()
        if self.cfg.pet_cls == "L2P" and self.cfg.model.backbone_kwargs.prompt_pool == 'flex':
            self.model.backbone.prompt.add_prompt()

        # if self.cfg.pet_cls.startswith('LAE'):
        self.model.head.append(self.datamodule.num_new_classes)
        if self.cfg.pet_cls == "PoolLoRA" and self.cfg.pet_kwargs.embed_key == "oracle" and self.current_task > 0:
            for pet in self.pets:
                pet.current_task = self.current_task
        self.model.to(self.device).train()

        n_tasks = self.current_task + 1
        self.val_acc = Accuracy().to(self.device)
        self.val_task_accs = nn.ModuleList([Accuracy().to(self.device) for _ in range(n_tasks)])
        self.val_task_local_accs = nn.ModuleList(
            [Accuracy().to(self.device) for _ in range(n_tasks)]
        )

    def filter_state_dict(self, state_dict):
        return {
            k: v
            for k, v in state_dict.items()
            if not k.startswith("model_wrap.")
        }

    def on_load_checkpoint(self, ckpt):
        state_dict = self.filter_state_dict(ckpt["state_dict"])
        self.load_state_dict(state_dict, strict=False)
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.current_epoch = ckpt["epoch"] + 1

    def on_save_checkpoint(self, ckpt):
        ckpt["state_dict"] = self.filter_state_dict(self.state_dict())
        ckpt["optimizer"] = self.optimizer.state_dict()
        ckpt["scheduler"] = self.scheduler.state_dict()
        ckpt["epoch"] = self.current_epoch

    @contextmanager
    def no_wrap(self):
        model_wrap, self.model_wrap = self.model_wrap, None
        try:
            yield
        finally:
            self.model_wrap = model_wrap

    def forward(self, *args, **kwargs):
        model = getattr(self, "model_wrap", None) or self.model
        return model(*args, **kwargs)

    def on_save_config(self, cfg: DictConfig):
        cfg.module = oc.create(oc.to_container(self.cfg))

    def run(self, mode: str = "train"):
        if mode == "eval":
            return self.evaluate()
        elif mode == "memtrain":
            if self.cfg.pet_cls == "GDumb":
                loader = self.datamodule.memory.get_data_loader(self.datamodule.cfg.dataloader.batch_size)
            else:
                loader = self.trainer.setup_dataloaders(self.datamodule.train_dataloader(with_memory=False, only_memory=True))
        else:
            loader = self.trainer.setup_dataloaders(self.train_loader)
        num_batches = len(loader)

        if self.cfg.model.adapt_query:
            if self.cfg.model.query.endswith('lae'):
                unfreeze(self.query_pets)
            elif self.cfg.model.query.endswith('l2p'):
                unfreeze(self.query_function.backbone.prompt)
            else:
                raise NotImplementedError

            for epoch in range(self.cfg.model.query_train_kwargs.num_epochs):
                self.train_query_epoch(loader, num_batches)
                self.evaluate_query(getattr(self, "val_loader", None))

            if self.cfg.model.query.endswith('lae'):
                freeze(self.query_pets)
            elif self.cfg.model.query.endswith('l2p'):
                freeze(self.query_function.backbone.prompt)
            else:
                raise NotImplementedError

        if self.cfg.pet_cls == 'LLS':
            logging.info(f"==> collect stats")
            with torch.no_grad():
                for i, batch in enumerate(loader):
                    if self.cfg.debug and i > 100:
                        break
                    batch = self.to_device(batch[:2])
                    self.model.backbone.collect_stats(batch[0], batch[1])
                logging.info(f"==> finalize stats")
                self.model.backbone.finalize_stats()

        self.train()
        num_epochs = self.cfg.num_epochs
        if not (self.cfg.pet_cls == "GDumb" or self.datamodule.cfg.memory.algo_name == "pdumb") or mode == "memtrain":
            for self.current_epoch in range(self.current_epoch, num_epochs):
                self.pre_train_epoch()
                self.train_epoch(loader, num_batches)
                if self.cfg.schedule_unit == "epoch":
                    self.scheduler.step()

                next_epoch = self.current_epoch + 1
                interval = self.cfg.eval_every_n_epoch
                if next_epoch % interval == 0 or next_epoch == self.cfg.num_epochs:
                    self.evaluate(getattr(self, "val_loader", None))
                    # self.trainer.save_checkpoint()
                self.post_train_epoch()

        if self.global_rank == 0 and self.datamodule.memory is not None and mode != "memtrain":
            if self.cfg.pet_cls == "GDumb" or 'mem' in self.cfg.pet_cls:
                self.datamodule.memory.update(loader)
            else:
                model = self.model.clone(freeze=True).eval()
                model.head.feature_mode = True
                kwargs = dict(mock_test=True, with_memory=False)
                loader_train = self.datamodule.train_dataloader(**kwargs)
                self.datamodule.memory.update(model, loader_train)

    def train_query_epoch(self, loader, num_batches):
        self.query_optimizer.zero_grad()
        super_batch = [[], []]
        for batch_idx, batch in enumerate(loader):
            super_batch[0].append(batch[0])
            super_batch[1].append(batch[1])
            if batch_idx % 1 != 0:
                continue
            else:
                super_batch = [torch.cat(super_batch[0]), torch.cat(super_batch[1])]
                loss = self.train_query_step(super_batch, batch_idx)
                self.backward(loss)

                self.query_optimizer.step()
                self.query_optimizer.zero_grad()
                super_batch = [[], []]
                if self.cfg.debug:
                    break

    def train_epoch(self, loader, num_batches):
        nt = len(str(self.datamodule.scenario_train.nb_tasks - 1))
        ne = len(str(self.cfg.num_epochs - 1))
        nb = len(str(num_batches - 1))
        na = max(self.cfg.accumulate_grad, 1)
        fmt = f"T%0{nt}d-E%0{ne}d-B%0{nb}d | "
        self.optimizer.zero_grad()
        for batch_idx, batch in enumerate(loader):
            if num_batches - batch_idx < na:  # skip
                continue

            self.pre_train_step()
            batch = self.to_device(batch[:2])
            skip_sync = na > 1 and (batch_idx + 1) % na != 0
            with self.trainer.no_backward_sync(self.model_wrap, skip_sync):
                with self.autocast():
                    loss, loss_dict = self.train_step(batch, batch_idx)
                if not self.cfg.model.head == "KMeansHead":
                    self.backward(loss / na)

            if (batch_idx + 1) % na == 0:
                if self.cfg.clip_grad_norm > 0:
                    args = (self.parameters(), self.cfg.clip_grad_norm)
                    loss_dict["grad_norm"] = nn.utils.clip_grad_norm_(*args)
                if self.cfg.clip_grad_value > 0:
                    args = (self.parameters(), self.cfg.clip_grad_value)
                    nn.utils.clip_grad_value_(params, *args)

                if not self.cfg.model.head == "KMeansHead":
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            if self.cfg.schedule_unit == "step":
                self.scheduler.step()

            next_step, interval = batch_idx + 1, self.cfg.log_every_n_step
            if next_step % interval == 0 or next_step == num_batches:
                msg = fmt % (self.current_task, self.current_epoch, batch_idx)
                msg += " | ".join(
                    [f"{k}: {v:.4f}" for k, v in loss_dict.items()]
                )
                msg += f" | lr: {self.optimizer.param_groups[0]['lr']:.8f}"
                logging.info(msg)
                loss_dict = {f"loss/{k}": v for k, v in loss_dict.items()}
            self.global_step += 1
            self.post_train_step()

            if self.cfg.debug and batch_idx > 1:
                break

    def pre_eval_epoch(self):
        self.model.eval()

        if self.cfg.pet_cls == "L2P" and self.cfg.model.backbone_kwargs.prompt_pool == 'flex':
            self.model.backbone.prompt.mode_train = False

        if self.cfg.pet_cls.startswith('Pool'):
            for pet in self.pets:
                pet.log_key_stats = True
                pet.mode = "eval"

    def eval_epoch(self, loader):
        task_ranges = []
        n_tasks = self.current_task + 1
        for t in range(n_tasks):
            s = task_ranges[-1][-1] + 1 if task_ranges else 0
            e = s + self.datamodule.num_classes_of(t)
            task_ranges.append(list(range(s, e)))

        for batch_idx, batch in enumerate(loader):
            output = self.eval_step(batch, batch_idx)
            target = batch[1]
            self.val_acc.update(output, target)
            for t in batch[2].long().unique().tolist():
                sel = batch[2] == t
                self.val_task_accs[t].update(output[sel], target[sel])
                t_range = task_ranges[t]
                output_local = output[sel][:, t_range]
                target_local = target[sel] - t_range[0]
                self.val_task_local_accs[t].update(output_local, target_local)

            if self.cfg.debug:
                break

    def eval_step(self, batch, batch_idx):
        return self(batch[0])

    def post_eval_epoch(self, *_):
        self.model.train()

    @torch.no_grad()
    def evaluate_query(self, loader: DataLoader = None):
        loader = self.val_loader if loader is None else loader
        loader = self.trainer.setup_dataloaders(loader)

        result = self.eval_query_epoch(loader)

        wb_log = {'Query Fine Sep': result[0],
                  'Query Coarse Sep': result[1]}

        if not self.cfg.debug:
            wandb.log(wb_log)
        else:
            print(wb_log)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader = None):
        loader = self.val_loader if loader is None else loader
        loader = self.trainer.setup_dataloaders(loader)

        self.val_acc.reset()
        _ = [acc.reset() for acc in self.val_task_accs]
        _ = [acc.reset() for acc in self.val_task_local_accs]

        self.pre_eval_epoch()
        result = self.eval_epoch(loader)
        self.post_eval_epoch(result)

        n_tasks = self.current_task + 1
        render = lambda ms: ", ".join([f"{m.compute() * 100:.2f}" for m in ms])
        logging.info(
            "==> Evaluation result %d"
            "\n\tAcc: %.2f"
            "\n\tGlobal Per Task Accs: %s"
            "\n\tGlobal Task Accs Avg: %.2f"
            "\n\tLocal Per Task Accs: %s",
            self.current_epoch,
            self.val_acc.compute() * 100,
            render(self.val_task_accs),
            sum([acc.compute() * 100 for acc in self.val_task_accs]) / n_tasks,
            render(self.val_task_local_accs),
        )

        if self.cfg.pet_cls.startswith("Pool") and self.cfg.pet_kwargs.log_key_stats:
            print("Logging pool keys to wandb...")
            keys = [[[key.cpu().tolist()] for key in pet.pool_keys.data] for pet in self.pets]
            key_dict = {f"pool_keys_block{b}": wandb.Table(data=block, columns=[f"pool_keys"]) for b, block in
                        enumerate(keys)}

            key_stats = {}
            for b, pet in enumerate(self.pets):
                pet_stats = pet.get_key_stats()
                if pet_stats is not None:
                    block_stats = [pet_stats['matched_keys']]
                    columns = [f"matched_keys"]
                    for k in range(self.cfg.pet_kwargs.pool_size):
                        block_stats.append(pet_stats['matched_labels'][k])
                        columns.append(f"matched_labels_key{k}")
                        block_stats.append(pet_stats['matched_coarse'][k])
                        columns.append(f"matched_coarse_key{k}")
                    key_stats[f"key_stats_block{b}"] = wandb.Table(data=[block_stats], columns=columns)
                    key_stats[f'Num Unique Keys B{b}'] = len(np.unique(pet_stats['matched_keys']))
                    key_stats[f'Pull Constraint B{b}'] = pet.reduce_sim.item()
                    key_stats[f'Push Constraint B{b}'] = pet.reduce_nkey_sim.item()
            key_stats['Num Unique Keys'] = np.mean([key_stats[f'Num Unique Keys B{b}'] for b in range(len(self.pets))])
            key_stats['Pull Constraint'] = np.mean([key_stats[f'Pull Constraint B{b}'] for b in range(len(self.pets))])
            key_stats['Push Constraint'] = np.mean([key_stats[f'Push Constraint B{b}'] for b in range(len(self.pets))])
        else:
            key_dict = {}
            key_stats = {}

        if self.cfg.pet_cls == 'L2P':
            prompt_stats = {}
            labels = result[-1]
            coarse_labels = torch.tensor([get_cifar100_mapping()[l.item()] for l in labels], device=labels.device)
            prompts = result[-2].mean(dim=1)
            num_classes = torch.unique(labels).shape[0]
            # compute prototype prompts for all classes
            fine_proto_prompts = torch.zeros(num_classes, prompts.shape[-1])
            for c in range(num_classes):
                fine_proto_prompts[c] = prompts[labels == c].mean(dim=0)
            coarse_proto_prompts = torch.zeros(20, prompts.shape[-1])
            for c in range(20):
                coarse_proto_prompts[c] = prompts[coarse_labels == c].mean(dim=0)
            global_proto_prompt = fine_proto_prompts.mean(dim=0)
            # expand the global prompt to the same size as the prototype prompts
            global_proto_prompt = global_proto_prompt.expand_as(prompts)
            # compute similarity of prompts to prototypes
            prompt_stats['Fine Prompt Similarity'] = torch.cosine_similarity(prompts, fine_proto_prompts[labels], dim=1).mean()
            prompt_stats['Coarse Prompt Similarity'] = torch.cosine_similarity(prompts, coarse_proto_prompts[coarse_labels], dim=1).mean()
            prompt_stats['Global Prompt Similarity'] = torch.cosine_similarity(prompts, global_proto_prompt, dim=1).mean()
            proto_prompts_table = wandb.Table(data=[[fine_proto_prompts.cpu().tolist(), list(range(num_classes)), [get_cifar100_mapping()[c] for c in range(num_classes)]]], columns=[f"fine_proto_prompts", 'fine_labels', 'coarse_labels'])
            prompt_stats['Prototype Prompts'] = proto_prompts_table
        else:
            prompt_stats = {}

        if self.cfg.pet_cls == 'LLS':
            labels = result[-1] # (B)
            prompts = result[-2] # (L, num_classes, prompt_dim)
            sim = result[-3] # (B, L, num_classes)

            lls_stats = calculate_lls_stats(sim, labels)

            unique_labels = torch.unique(labels).tolist()
            coarse_mapping = get_cifar100_mapping()
            coarse_proto_sim = torch.zeros(20)
            for c in range(20):
                idxs = []
                for k, v in coarse_mapping.items():
                    if v == c and k in unique_labels:
                        idxs.append(k)
                if len(idxs) > 0:
                    coarse_proto_prompt = prompts[:, torch.tensor(idxs), :].mean(dim=1).unsqueeze(1)
                    coarse_proto_sim[c] = torch.cosine_similarity(prompts, coarse_proto_prompt, dim=2).mean()

            prompt_stats['Coarse Prompt Similarity'] = coarse_proto_sim.mean().item()
            prompt_stats['Global Prompt Similarity'] = torch.cosine_similarity(prompts, prompts.mean(dim=1).unsqueeze(1), dim=2).mean().item()

        else:
            lls_stats = {}

        if self.cfg.pet_cls == "GDumb" and hasattr(self.datamodule.memory, 'labels'):
            stored_labels = {'mem_labels': self.datamodule.memory.labels}
        else:
            stored_labels = {}

        wb_log = {
            "Global Acc": float(self.val_acc.compute() * 100),
            "Predictions": result[0],
            **{f"Global Acc T{t + 1}": float(acc.compute() * 100) for t, acc in enumerate(self.val_task_accs)},
            **{f"Local Acc T{t + 1}": float(acc.compute() * 100) for t, acc in enumerate(self.val_task_local_accs)},
            **key_dict,
            **stored_labels,
            **key_stats,
            **prompt_stats,
            **lls_stats,
        }
        if not self.cfg.debug:
            wandb.log(wb_log)
        else:
            logging.info(wb_log)

    def configure_optimizer(
            self, *modules: List[nn.Module]
    ) -> Tuple[Optimizer, LRScheduler]:
        modules = modules if modules else [self.model]
        optimizer = create_optimizer(self.cfg.optimizer, *modules)
        num_steps = self.cfg.num_epochs
        if self.cfg.schedule_unit == "step":
            num_steps *= len(self.datamodule.train_dataloader())
        elif self.cfg.schedule_unit == "none":
            num_steps = float("inf")
        scheduler = create_scheduler(self.cfg.scheduler, optimizer, num_steps)
        return optimizer, scheduler
