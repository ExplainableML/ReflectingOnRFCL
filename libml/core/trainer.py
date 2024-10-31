# -*- coding: utf-8 -*-
import os.path
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import wandb
from absl import logging
from omegaconf import OmegaConf as oc


from ..utils.config import build_config
from ..utils.tensorboard import TensorboardWriter
from .abc import DataModuleABC, ModuleABC, TrainerABC
from .datamodule import DataConf
from .module import ModuleConf


@dataclass
class TrainerConf:
    seed_everything: int = 42
    accelerator: str = "gpu"
    strategy: Optional[str] = None
    devices: int = 1
    num_nodes: int = 1
    precision: int = 32
    benchmark: bool = True
    deterministic: bool = True
    checkpoint: Optional[str] = None
    wandb: Dict[str, Any] = None


_FABRIC_FLAGS = ["accelerator", "strategy", "devices", "num_nodes", "precision"]


def get_lite_flags(cfg: TrainerConf) -> Dict[str, Any]:
    return {k: getattr(cfg, k) for k in _FABRIC_FLAGS}


class Trainer(TrainerABC):
    log_dir: str
    ckpt_dir: str

    def __init__(self, cfg: TrainerConf, base_dir: str, **kwargs):
        kwargs = dict(**get_lite_flags(cfg), **kwargs)
        if kwargs.get("devices", 1) < 2 and kwargs.get("num_nodes", 1) < 2:
            strategy = kwargs.get("strategy", None)
            if strategy is not None:
                logging.warn(
                    f"Strategy is set as {strategy}, but there is no more "
                    f"than 1 device, reset it as None."
                )
            kwargs["strategy"] = None
        super().__init__(**kwargs)

        self.cfg = cfg
        self.base_dir = base_dir
        self.wandb_id = None

    def setup_task(self):
        task_id = self.datamodule.current_task
        self.log_dir = Path(self.base_dir)
        self.ckpt_dir = os.path.join(self.log_dir, "checkpoints", self.cfg.experiment, str(self.cfg.seed_everything))

        #if self.is_global_zero and self.cfg.checkpoint:
        #    self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        #    logging.get_absl_handler().use_absl_log_file("log", self.log_dir)
        #    self.save_config()

        self.module.setup()

        self.module.current_epoch, self.module.global_step = 0, 0
        if task_id == 0:
            if self.cfg.checkpoint:
                # check if there is a checkpoint
                if os.path.exists(self.ckpt_dir):
                    logging.info(f"Checkpoint found in {self.ckpt_dir}, load it.")
                    ckpt = torch.load(f'{self.ckpt_dir}/last.ckpt', map_location=torch.device('cpu'))
                    logging.info(f"Resume at task {ckpt['current_task']} epoch {ckpt['epoch']}")
                    for self.datamodule.current_task in range(1, ckpt['current_task']+1):
                        self.module.setup()
                    self.load_checkpoint(ckpt)
                    self.init_wandb()
                    self.datamodule.current_task = ckpt['current_task']+1
                    logging.info(f"Resume at task {self.datamodule.current_task} epoch {self.module.current_epoch}")
                else:
                    logging.info(f"No checkpoint found in {self.ckpt_dir}, start from scratch.")
                    os.makedirs(self.ckpt_dir, exist_ok=True)
                    self.init_wandb()
            else:
                self.init_wandb()

    def init_wandb(self):
        if self.cfg.module.debug:
            return
        if self.wandb_id is None or not self.cfg.wandb.resume:
            self.wandb_id = wandb.util.generate_id()
        wandb.init(project=self.cfg.wandb.project,
                   entity=self.cfg.wandb.entity,
                   notes=self.cfg.wandb.notes,
                   id=self.wandb_id,
                   config=oc.to_container(self.cfg, resolve=True, throw_on_missing=True),
                   settings=wandb.Settings(_service_wait=300))
        wandb.run.name = f"{self.cfg.module.pet_cls}"

    def load_checkpoint(self, ckpt: dict):
        self.module.on_load_checkpoint(ckpt)
        self.datamodule.on_load_checkpoint(ckpt)
        self.wandb_id = ckpt['wandb_id']

    def save_checkpoint(self):
        if self.is_global_zero and self.cfg.checkpoint:
            ckpt, current_epoch = dict(), self.module.current_epoch
            self.module.on_save_checkpoint(ckpt)
            self.datamodule.on_save_checkpoint(ckpt)
            ckpt['wandb_id'] = self.wandb_id
            self.save(ckpt, f'{self.ckpt_dir}/last.ckpt')

    def save_config(self):
        cfg = oc.create(oc.to_container(self.cfg))
        self.datamodule.on_save_config(cfg)
        self.module.on_save_config(cfg)
        oc.save(cfg, self.log_dir / "config.yaml")

    def run_task(self, mode: str = "train"):
        self.module.run(mode)

    def run(self, mode: str = "train"):
        self.launch()
        self.seed_everything(self.cfg.seed_everything)

        torch.backends.cudnn.benchmark = self.cfg.benchmark
        torch.backends.cudnn.deterministic = self.cfg.deterministic

        self.cfg.alsologtostderr = True
        self.cfg.showprefixforinfo = False
        if not self.is_global_zero:
            self.cfg.verbosity = -1000  # disable logging
            Path(self.base_dir).rmdir()  # ddp launch issue
        self.base_dir = self.broadcast(self.base_dir)  # ddp launch issue

        self.module.datamodule = self.datamodule
        self.module.trainer = self
        self.module.device = self.device

        self.setup_task()
        dm = self.datamodule
        for dm.current_task in range(dm.current_task, dm.num_tasks):
            logging.info(f"****** Task {dm.current_task} ******")
            if dm.current_task > 0:
                self.setup_task()
            self.run_task(mode)
            #self.save_checkpoint()
            if mode == "eval":
                break
        if self.cfg.module.prune != 0:
            assert self.module.cfg.pet_cls in ["L2P", 'CODA'] and hasattr(self.module.model.backbone, 'prompt')
            logging.info(f"****** Pruning ******")
            self.module.model.backbone.prompt.prune(self.cfg.module.prune, 'random')
            self.run_task('eval')
        if self.module.cfg.pet_cls == "GDumb" or self.datamodule.cfg.memory.algo_name == "pdumb":
            self.datamodule.current_task += 1
            self.module.current_epoch = 0
            logging.info(f"****** Training on Memory ******")
            self.run_task('memtrain')
        logging.info(f"****** It'S Done ******")
