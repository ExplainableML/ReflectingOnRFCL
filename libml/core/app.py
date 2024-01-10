# -*- coding: utf-8 -*-

import wandb
import os
from omegaconf import DictConfig, OmegaConf
from dataclasses import dataclass
from pathlib import Path
from typing import Type
from absl import app, flags

from ..utils.config import build_config
from .datamodule import DataConf, DataModule
from .module import Module, ModuleConf
from .trainer import Trainer, TrainerConf

FLAGS = flags.FLAGS
flags.DEFINE_bool("m", True, "multirun")
flags.DEFINE_string("config-name", "", "config name")
#flags.DEFINE_string("config", "", "config file name")
#flags.DEFINE_string("config_dir", "config", "config directory")
#flags.DEFINE_bool("print_config", False, "print config and exit")
#flags.DEFINE_bool("evaluate", False, "evaluate mode")
#flags.DEFINE_bool("debug", False, "debug mode")


@dataclass
class Conf(TrainerConf):
    data: DataConf = DataConf()
    module: ModuleConf = ModuleConf()


class App:
    def __init__(
        self,
        config: DictConfig,
        trainer_cls: Type[Trainer] = Trainer,
        datamodule_cls: Type[DataModule] = DataModule,
        module_cls: Type[Module] = Module,
        config_cls: Type[Conf] = Conf,
        root: Path = Path.cwd(),
        **kwargs,
    ):
        self.config = config
        self.trainer_cls = trainer_cls
        self.datamodule_cls = datamodule_cls
        self.module_cls = module_cls
        self.config_cls = config_cls
        self.root = root
        self.kwargs = kwargs

    def main(self, args):
        if not self.config.module.debug:
            wandb.init(project=self.config.wandb.project,
                       entity=self.config.wandb.entity,
                       notes=self.config.wandb.notes,
                       config=OmegaConf.to_container(self.config, resolve=True, throw_on_missing=True),
                       settings=wandb.Settings(_service_wait=300))
            wandb.run.name = f"{self.config.module.pet_cls}"
        datamodule = self.datamodule_cls(self.config.data)
        module = self.module_cls(self.config.module)
        trainer = self.trainer_cls(self.config, os.getcwd(), **self.kwargs)
        trainer.attach(module, datamodule)
        trainer.run(mode="eval" if self.config.evaluate else "train")

    def run(self):
        app.run(self.main)
