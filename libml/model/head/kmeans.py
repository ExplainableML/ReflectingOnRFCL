# -*- coding: utf-8 -*-
"""
This script is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

import torch
import torch.nn as nn


class KMeansHead(nn.Module):
    feature_mode: bool = False

    def __init__(
        self,
        num_classes: int,
        num_features: int = 2048,
        top_k: int = 5,
        mem_size: int = 5000,
        pool: nn.Module = nn.AdaptiveAvgPool2d(1),
        neck: nn.Module = nn.Identity(),
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_features = num_features
        self.seen_samples = 0
        self.top_k = top_k
        self.mem_size = mem_size
        self.samples = torch.zeros((mem_size, num_features))
        self.targets = torch.zeros((mem_size, num_classes))

        self.setup(pool, neck)

    def setup(
        self,
        pool: nn.Module = nn.AdaptiveAvgPool2d(1),
        neck: nn.Module = nn.Identity(),
    ):
        self.pool, self.neck = pool, neck

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def classify(self, features):
        features = self.l2_normalize(features, dim=1)
        similarity = torch.matmul(features.cpu(), self.samples.T)
        _, idxs = torch.topk(similarity, self.top_k, dim=1)
        votes = self.targets[idxs]
        pred = torch.sum(votes, dim=1)
        return pred.to(features.device)

    def append(self, num_nwe_classes: int):
        pass

    def forward(self, features: torch.Tensor, batch: tuple):
        target = batch[1] if len(batch) == 2 else None
        features = self.pool(features).flatten(1)
        features = self.neck(features)
        if self.seen_samples < self.mem_size and target is not None:
            norm_input = self.l2_normalize(features, dim=1)
            self.samples[self.seen_samples: self.seen_samples + features.shape[0]] = norm_input
            self.targets[self.seen_samples: self.seen_samples + features.shape[0]] = torch.eye(self.num_classes)[target.long()]
            self.seen_samples += features.shape[0]
        return self.classify(features)
