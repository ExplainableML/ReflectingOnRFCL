# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from collections import defaultdict
from typing import List
import torch
import torch.nn as nn
from absl import logging
from torch.utils.data.dataloader import DataLoader

from .base import Memory


class Herding(Memory):
    def select(self, features: torch.Tensor, num_samples: int) -> List[int]:
        num_samples = min(features.shape[0], num_samples)

        assert num_samples > 0

        mu_t = mu = features.mean(dim=0)
        selection, num_selected = torch.zeros_like(features[:, 0]), 0

        num_iters = 0
        while num_selected < num_samples and num_iters < 1000:
            num_iters += 1
            index = features.matmul(mu_t).argmax()
            if selection[index] == 0:
                num_selected += 1
                selection[index] = num_selected
            mu_t = mu_t + mu - features[index]

        selection[selection == 0] = 10000
        selected_indices = selection.argsort()[:num_samples].tolist()

        return selected_indices


class Random(Memory):
    def select(self, indices, num_samples: int) -> List[int]:
        num_samples = min(indices.shape[0], num_samples)
        selected_indices = torch.randperm(indices.shape[0])[:num_samples].tolist()
        return selected_indices

    def update(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        dry_run: bool = False,
    ) -> List[List[int]]:
        cls_indices = defaultdict(list)
        offset, device = 0, next(model.parameters()).device
        for _, batch in enumerate(dataloader):
            target = batch[1]
            indices = torch.arange(target.shape[0]) + offset
            for t in target.unique().tolist():
                selected = target == t
                cls_indices[t].append(indices[selected])
            offset += target.shape[0]

        cls_indices = {k: torch.cat(v) for k, v in cls_indices.items()}

        n_old, n_new = min(cls_indices.keys()), len(cls_indices)
        container = self.container[:n_old]
        num_samples_per_class = self.num_samples_per_class
        if num_samples_per_class < 1:  # dynamic adjust
            num_samples_per_class = self.max_size // (n_new + n_old)
            container = [
                self.delete(item, num_samples_per_class)[0]
                for item in container
            ]

        container = container + [[] for _ in range(n_new)]
        for t in sorted(cls_indices.keys()):
            indices = cls_indices[t]
            selected = self.select(indices, num_samples_per_class)
            container[t] = cls_indices[t][selected].tolist()
            logging.info(f"Class {t}: {len(container[t])} samples selected.")

        if not dry_run:
            self.container = container

        return container
