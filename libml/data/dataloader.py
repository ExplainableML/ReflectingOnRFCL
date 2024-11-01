# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from dataclasses import dataclass

from omegaconf import OmegaConf as oc
from torch.utils.data import DataLoader


@dataclass
class DataLoaderConf:
    batch_size: int = 24
    batch_size_val: int = 0
    num_workers: int = 4
    pin_memory: bool = True
    drop_last: bool = True


def create_dataloader(
    dataset,
    config: DataLoaderConf,
    train: bool = True,
):
    kwargs = oc.to_container(config)
    batch_size_val = kwargs.pop("batch_size_val")
    if not train and batch_size_val > 0:
        kwargs["batch_size"] = batch_size_val
    kwargs["drop_last"] = kwargs["drop_last"] and train
    return DataLoader(dataset, **kwargs, shuffle=train)
