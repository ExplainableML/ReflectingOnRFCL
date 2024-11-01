# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  Code adapted from https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
#  ------------------------------------------------------------------------------------------

import math
import time
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..misc.scaler import Scaler


class LinearLoRA(nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            rank: int = 5,
            scale: Optional[float] = None,
    ):
        super().__init__()

        assert rank > 0

        self.lora_A = nn.Parameter(torch.zeros((rank, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank)))
        self.scale = Scaler(scale)
        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, module: nn.Linear, input: torch.Tensor):
        weight = self.lora_B @ self.lora_A
        output = F.linear(input, module.weight + weight, module.bias)
        return output


class KVLoRA(nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            rank: Union[int, Tuple[int]] = 5,
            scale: Union[None, float, Tuple[float, float]] = None,
    ):
        super().__init__()

        assert rank > 0

        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.zeros((rank, in_features))) for _ in range(2)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.zeros((out_features, rank))) for _ in range(2)]
        )

        if not isinstance(scale, tuple):
            scale = (scale, scale)
        self.scale = nn.ModuleList([Scaler(scale[0]), Scaler(scale[1])])

        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        for i in range(2):
            nn.init.kaiming_uniform_(self.lora_A[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[i])

    def forward(self, module: nn.Linear, input: torch.Tensor):
        items = zip(self.scale, self.lora_A, self.lora_B)
        weight = torch.cat([s(B @ A) for s, A, B in items], dim=0)
        zeros = torch.zeros_like(module.weight)[: -weight.shape[0]]
        weight = torch.cat([zeros, weight], dim=0)
        output = F.linear(input, module.weight + weight, module.bias)
        return output


class Conv2dLoRA(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            rank: int = 5,
            scale: Optional[float] = None,
    ):
        super().__init__()

        self.lora_A = nn.Parameter(
            torch.zeros((rank * kernel_size, in_channels * kernel_size))
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_channels * kernel_size, rank * kernel_size))
        )
        self.scale = Scaler(scale)

        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, module: nn.Conv2d, input: torch.Tensor):
        weight = self.scale(self.lora_B @ self.lora_A).view(module.weight.shape)
        output = F.conv2d(
            input,
            module.weight + weight,
            module.bias,
            module.stride,
            module.padding,
            module.dilation,
            module.groups,
        )
        return output


class KVLoRAPool(nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            pool_size: int = None,
            use_key: bool = True,
            key_init: str = "zero",
            top_k: int = 1,
            top_n: int = 1,
            embed_key: str = "input",
            rank: Union[int, Tuple[int]] = 5,
            scale: Union[None, float, Tuple[float, float]] = None,
            batchwise: bool = False,
            log_key_stats: bool = False,
            use_train_oracle: bool = False,
            train_oracle_key: str = 'None',
    ):
        super().__init__()

        assert rank > 0

        self.pool_size = pool_size
        self.use_key = use_key
        self.top_k = top_k
        self.top_n = top_n
        self.embed_key = embed_key
        self.current_task = 0
        self.current_labels = None
        self.cls_features = None
        self.mapping = get_cifar100_mapping()
        self.batchwise = batchwise
        self.log_key_stats = log_key_stats
        self.key_stats = {'matched_keys': [],
                          'matched_labels': [[] for _ in range(self.pool_size)],
                          'matched_coarse': [[] for _ in range(self.pool_size)]}
        self.mode = 'train'
        self.use_train_oracle = use_train_oracle
        self.train_oracle_key = train_oracle_key

        if self.pool_size:
            self.A_pool = nn.ParameterList(
                [nn.Parameter(torch.zeros((pool_size, rank, in_features))) for _ in range(2)]
            )
            self.B_pool = nn.ParameterList(
                [nn.Parameter(torch.zeros((pool_size, out_features, rank))) for _ in range(2)]
            )
        else:
            raise NotImplementedError

        if self.use_key:
            key_shape = (pool_size, in_features)
            if key_init == "zero":
                self.pool_keys = nn.Parameter(torch.zeros(key_shape))
            elif key_init == "uniform":
                self.pool_keys = nn.Parameter(torch.randn(key_shape))
                nn.init.uniform_(self.pool_keys, -1, 1)
        else:
            raise NotImplementedError

        if not isinstance(scale, tuple):
            scale = (scale, scale)
        self.scale = nn.ModuleList([Scaler(scale[0]), Scaler(scale[1])])

        self.reduce_sim = 0
        self.reduce_nkey_sim = 0

        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        for i in range(2):
            for p in range(self.pool_size):
                nn.init.kaiming_uniform_(self.A_pool[i][p], a=math.sqrt(5))
                nn.init.zeros_(self.B_pool[i][p])

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, module: nn.Linear, input: torch.Tensor):
        self.reduce_sim, self.reduce_nkey_sim = 0, 0
        b, n, c = input.shape
        if self.embed_key == 'mean':
            input_key = torch.mean(input, dim=1)
        elif self.embed_key == 'max':
            input_key = torch.max(input, dim=1)[0]
        elif self.embed_key == 'mean_max':
            input_key = torch.max(input, dim=1)[0] + 2 * torch.mean(input, dim=1)
        elif self.embed_key == 'random':
            input_key = torch.randn(b, c).to(input.device)
        elif self.embed_key == 'cls':
            assert self.cls_features is not None
            input_key = self.cls_features[:, 0]
        elif self.embed_key == 'oracle' or self.embed_key.endswith('labels'):
            input_key = torch.zeros(b, c).to(input.device)

        else:
            raise NotImplementedError

        pool_keys_norm = self.l2_normalize(self.pool_keys, dim=1)
        input_key_norm = self.l2_normalize(input_key, dim=1)

        similarity = torch.matmul(input_key_norm, pool_keys_norm.T)
        _, idxs = torch.topk(similarity, self.top_k, dim=1)
        # if embed_key is oracle select always the key of the current task
        if self.embed_key == 'oracle':
            assert self.top_k == 1
            if isinstance(self.current_task, int):
                idxs = torch.zeros_like(idxs)
                idxs[:, 0] = self.current_task
            else:
                idxs = self.current_task.unsqueeze(1).long()
                if idxs.shape[0] != input.shape[0]:
                    idxs = torch.cat([idxs, torch.zeros(input.shape[0] - idxs.shape[0], 1).long().to(idxs.device)],
                                     dim=0)
        elif self.embed_key.endswith('labels') or (self.use_train_oracle and self.mode == 'train'):
            assert self.top_k == 1 and self.current_labels is not None
            idxs = torch.zeros_like(idxs)
            for i, label in enumerate(self.current_labels):
                if self.embed_key.startswith('coarse') or self.train_oracle_key.startswith('coarse'):
                    assert self.pool_size == 20, 'set pool size to 20 for cifar100 coarse labels'
                    idxs[i, 0] = self.mapping[label.item()]
                elif 'group' in self.embed_key or 'group' in self.train_oracle_key:
                    group_size = int(self.embed_key.split('_')[0]) if 'group' in self.embed_key else int(self.train_oracle_key.split('_')[0])
                    assert self.pool_size == 100 // group_size, 'set pool size to 100/group_size'
                    self.mapping = get_cifar100_groups(group_size)
                    idxs[i, 0] = self.mapping[label.item()]
                elif 'cluster' in self.embed_key or 'cluster' in self.train_oracle_key:
                    n_cluster = int(self.embed_key.split('_')[0]) if 'cluster' in self.embed_key else int(self.train_oracle_key.split('_')[0])
                    assert self.pool_size == 100 // n_cluster, 'set pool size to 100/n_cluster'
                    self.mapping = get_cifar100_clusters(n_cluster)
                    idxs[i, 0] = self.mapping[label.item()]
                else:
                    assert self.pool_size == 100, 'set pool size to 100 for cifar100 fine labels'
                    idxs[i, 0] = label.item()

        if self.batchwise:
            prompt_id, id_counts = torch.unique(idxs, return_counts=True, sorted=True)
            _, major_idx = torch.topk(id_counts, k=self.top_k)  # top_k
            major_id = prompt_id[major_idx]  # top_k
            idxs = major_id.expand(input.shape[0], -1)

            weight = torch.zeros_like(module.weight)
            for k in range(self.top_k):
                lora_A = [self.A_pool[i][major_id[k]].squeeze(0) for i in range(2)]
                lora_B = [self.B_pool[i][major_id[k]].squeeze(0) for i in range(2)]

                items = zip(self.scale, lora_A, lora_B)
                w = torch.cat([s(B @ A) for s, A, B in items], dim=0)
                zeros = torch.zeros_like(module.weight)[: -w.shape[0]]
                w = torch.cat([zeros, w], dim=0)
                weight += w
            output = F.linear(input, module.weight + weight, module.bias)
        else:
            weight = torch.zeros_like(module.weight).expand(b, -1, -1)
            for k in range(self.top_k):
                lora_A = [self.A_pool[i][idxs[:, k]].squeeze(0) for i in range(2)]
                lora_B = [self.B_pool[i][idxs[:, k]].squeeze(0) for i in range(2)]
                items = zip(self.scale, lora_A, lora_B)
                w = torch.cat([s(B @ A) for s, A, B in items], dim=1)
                zeros = torch.zeros_like(weight)[:, : -w.shape[1]]
                w = torch.cat([zeros, w], dim=1)
                weight = w

            output = F.linear(input, module.weight, module.bias) + torch.bmm(input, weight.permute(0, 2, 1))

        sample_sim = torch.matmul(input_key_norm, input_key_norm.T)
        _, sample_idxs = torch.topk(sample_sim, self.top_n, dim=1, largest=False)
        for n in range(self.top_n):
            neg_key_idxs = idxs.gather(0, sample_idxs[:, n].unsqueeze(1))
            nkey_key_sim = similarity.gather(1, neg_key_idxs)
            self.reduce_nkey_sim += torch.sum(nkey_key_sim) / b  # Scalar

        batched_key_norm = pool_keys_norm[idxs]
        input_key_norm = input_key_norm.unsqueeze(1)  # B, 1, C
        sim = batched_key_norm * input_key_norm  # B, top_k, C
        self.reduce_sim += torch.sum(sim) / b  # Scalar

        #if self.log_key_stats:
        #    self.update_key_stats(idxs)
        return output

    def update_key_stats(self, idxs, k=0):
        assert self.current_labels is not None
        matched_labels, matched_coarse = [], []
        matched_keys = idxs[:, k].cpu().numpy()
        labels = self.current_labels.cpu().numpy()
        coarse = [self.mapping[label] for label in labels]
        for i in range(self.pool_size):
            key_ids = matched_keys == i
            matched_labels.append(labels[key_ids])
            matched_coarse.append(np.array(coarse)[key_ids])
            self.key_stats['matched_labels'][i] += labels[key_ids].tolist()
            self.key_stats['matched_coarse'][i] += np.array(coarse)[key_ids].tolist()
        self.key_stats['matched_keys'] += matched_keys.tolist()

    def get_key_stats(self):
        key_stats = self.key_stats
        self.key_stats = {'matched_keys': [],
                          'matched_labels': [[] for _ in range(self.pool_size)],
                          'matched_coarse': [[] for _ in range(self.pool_size)]}
        if len(key_stats['matched_keys']) == 0:
            return None
        else:
            return key_stats


def get_cifar100_mapping():
    return {0: 4, 1: 1, 2: 14, 3: 8, 4: 0, 5: 6, 6: 7, 7: 7, 8: 18, 9: 3, 10: 3, 11: 14, 12: 9, 13: 18, 14: 7, 15: 11,
            16: 3, 17: 9, 18: 7, 19: 11, 20: 6, 21: 11, 22: 5, 23: 10, 24: 7, 25: 6, 26: 13, 27: 15, 28: 3, 29: 15,
            30: 0, 31: 11, 32: 1, 33: 10, 34: 12, 35: 14, 36: 16, 37: 9, 38: 11, 39: 5, 40: 5, 41: 19, 42: 8, 43: 8,
            44: 15, 45: 13, 46: 14, 47: 17, 48: 18, 49: 10, 50: 16, 51: 4, 52: 17, 53: 4, 54: 2, 55: 0, 56: 17, 57: 4,
            58: 18, 59: 17, 60: 10, 61: 3, 62: 2, 63: 12, 64: 12, 65: 16, 66: 12, 67: 1, 68: 9, 69: 19, 70: 2, 71: 10,
            72: 0, 73: 1, 74: 16, 75: 12, 76: 9, 77: 13, 78: 15, 79: 13, 80: 16, 81: 19, 82: 2, 83: 4, 84: 6, 85: 19,
            86: 5, 87: 5, 88: 8, 89: 19, 90: 18, 91: 1, 92: 2, 93: 15, 94: 6, 95: 0, 96: 17, 97: 8, 98: 14, 99: 13}


def get_cifar100_groups(group_size=2):
    assert group_size == 2
    return {0: 4, 1: 4, 2: 3, 3: 0, 4: 0, 5: 2, 6: 1, 7: 1, 8: 2, 9: 3, 10: 8, 11: 9, 12: 5, 13: 9, 14: 6, 15: 7,
            16: 8, 17: 5, 18: 6, 19: 7, 20: 10, 21: 12, 22: 13, 23: 14, 24: 14, 25: 10, 26: 11, 27: 12, 28: 13,
            29: 11, 30: 19, 31: 15, 32: 17, 33: 15, 34: 16, 35: 17, 36: 19, 37: 18, 38: 16, 39: 18, 40: 24, 41: 22,
            42: 20, 43: 20, 44: 21, 45: 21, 46: 24, 47: 23, 48: 22, 49: 23, 50: 26, 51: 28, 52: 25, 53: 27, 54: 29,
            55: 26, 56: 28, 57: 27, 58: 29, 59: 25, 60: 32, 61: 33, 62: 34, 63: 31, 64: 30, 65: 31, 66: 30, 67: 33,
            68: 32, 69: 34, 70: 39, 71: 37, 72: 35, 73: 39, 74: 35, 75: 38, 76: 37, 77: 36, 78: 38, 79: 36, 80: 41,
            81: 43, 82: 44, 83: 44, 84: 42, 85: 40, 86: 43, 87: 42, 88: 41, 89: 40, 90: 46, 91: 48, 92: 49, 93: 45,
            94: 49, 95: 45, 96: 46, 97: 47, 98: 47, 99: 48}


def get_cifar100_clusters(size=2):
    if size == 2:
        return {0: 2, 1: 4, 2: 0, 3: 1, 4: 1, 5: 0, 6: 1, 7: 1, 8: 0, 9: 3,
                10: 7, 11: 9, 12: 5, 13: 5, 14: 8, 15: 6, 16: 7, 17: 5, 18: 8, 19: 6,
                20: 12, 21: 10, 22: 13, 23: 14, 24: 11, 25: 12, 26: 10, 27: 10, 28: 13, 29: 10,
                30: 17, 31: 18, 32: 19, 33: 18, 34: 16, 35: 19, 36: 19, 37: 18, 38: 16, 39: 15,
                40: 24, 41: 21, 42: 20, 43: 20, 44: 20, 45: 20, 46: 23, 47: 22, 48: 21, 49: 22,
                50: 26, 51: 26, 52: 25, 53: 27, 54: 28, 55: 26, 56: 25, 57: 27, 58: 29, 59: 25,
                60: 33, 61: 32, 62: 30, 63: 31, 64: 31, 65: 31, 66: 31, 67: 31, 68: 33, 69: 34,
                70: 39, 71: 37, 72: 36, 73: 35, 74: 36, 75: 36, 76: 38, 77: 36, 78: 36, 79: 36,
                80: 41, 81: 40, 82: 42, 83: 44, 84: 43, 85: 40, 86: 43, 87: 43, 88: 41, 89: 40,
                90: 47, 91: 46, 92: 48, 93: 46, 94: 49, 95: 46, 96: 47, 97: 46, 98: 49, 99: 45}
    elif size == 5:
        return {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0,
                10: 2, 11: 2, 12: 3, 13: 3, 14: 2, 15: 2, 16: 2, 17: 3, 18: 2, 19: 2,
                20: 4, 21: 5, 22: 4, 23: 5, 24: 5, 25: 4, 26: 5, 27: 5, 28: 4, 29: 5,
                30: 7, 31: 6, 32: 6, 33: 6, 34: 6, 35: 6, 36: 6, 37: 6, 38: 6, 39: 6,
                40: 9, 41: 9, 42: 8, 43: 8, 44: 9, 45: 9, 46: 9, 47: 8, 48: 9, 49: 8,
                50: 11, 51: 11, 52: 11, 53: 10, 54: 11, 55: 11, 56: 11, 57: 10, 58: 11, 59: 11,
                60: 13, 61: 12, 62: 12, 63: 12, 64: 12, 65: 12, 66: 12, 67: 12, 68: 13, 69: 13,
                70: 14, 71: 15, 72: 14, 73: 15, 74: 14, 75: 14, 76: 15, 77: 14, 78: 14, 79: 14,
                80: 17, 81: 17, 82: 16, 83: 16, 84: 17, 85: 17, 86: 17, 87: 17, 88: 17, 89: 17,
                90: 19, 91: 18, 92: 19, 93: 18, 94: 19, 95: 18, 96: 19, 97: 18, 98: 19, 99: 18}
    else:
        raise NotImplementedError
