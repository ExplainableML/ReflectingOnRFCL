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
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..misc.scaler import Scaler


class LinearVeRA(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        rank: int = 5,
        scale: Optional[float] = None,
        d_init: float = 5,
    ):
        super().__init__()

        assert rank > 0

        self.lora_A = nn.Parameter(torch.zeros((rank, in_features)), requires_grad=False)
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank)), requires_grad=False)
        self.vera_b = nn.Parameter(torch.zeros(in_features))
        self.vera_d = nn.Parameter(torch.zeros(rank))
        self.d_init = d_init
        self.scale = Scaler(scale)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_B, a=math.sqrt(5))
        nn.init.zeros_(self.vera_b)
        nn.init.constant_(self.vera_d, self.d_init)

    def forward(self, module: nn.Linear, input: torch.Tensor):
        weight = torch.diag(self.vera_b) @ self.lora_B @ torch.diag(self.vera_d) @ self.lora_A
        output = F.linear(input, module.weight + weight, module.bias)
        return output


class KVVeRA(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        rank: Union[int, Tuple[int]] = 5,
        scale: Union[None, float, Tuple[float, float]] = None,
        d_init: float = 5,
    ):
        super().__init__()

        assert rank > 0

        self.lora_A = nn.ParameterList(
            [torch.zeros((rank, in_features)) for _ in range(2)]
        )
        self.lora_B = nn.ParameterList(
            [torch.zeros((out_features, rank)) for _ in range(2)]
        )
        self.vera_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(in_features)) for _ in range(2)]
        )
        self.vera_d = nn.ParameterList(
            [nn.Parameter(torch.zeros(rank)) for _ in range(2)]
        )
        self.d_init = d_init

        if not isinstance(scale, tuple):
            scale = (scale, scale)
        self.scale = nn.ModuleList([Scaler(scale[0]), Scaler(scale[1])])

        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        for i in range(2):
            nn.init.kaiming_uniform_(self.lora_A[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.lora_B[i], a=math.sqrt(5))
            nn.init.zeros_(self.vera_b[i])
            nn.init.constant_(self.vera_d[i], self.d_init)

    def forward(self, module: nn.Linear, input: torch.Tensor):
        items = zip(self.scale, self.lora_A, self.lora_B, self.vera_b, self.vera_d)
        weight = torch.cat([s(torch.diag(b) @ B @ torch.diag(d) @ A) for s, A, B, b, d in items], dim=0)
        zeros = torch.zeros_like(module.weight)[: -weight.shape[0]]
        weight = torch.cat([zeros, weight], dim=0)
        output = F.linear(input, module.weight + weight, module.bias)
        return output


class KVVeRAPool(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        A,
        B,
        pool_size: int = None,
        use_key: bool = True,
        key_init: str = "zero",
        top_k: int = 1,
        embed_key: str = "input",
        rank: Union[int, Tuple[int]] = 5,
        scale: Union[None, float, Tuple[float, float]] = None,
        batchwise: bool = False,
        d_init: float = 5,
    ):
        super().__init__()

        assert rank > 0

        self.pool_size = pool_size
        self.use_key = use_key
        self.top_k = top_k
        self.embed_key = embed_key
        self.current_task = 0
        self.batchwise = batchwise
        self.d_init = d_init

        self.lora_A = A
        self.lora_B = B
        if pool_size:
            self.b_pool = nn.ParameterList(
                [nn.Parameter(torch.zeros((pool_size, in_features))) for _ in range(2)]
            )
            self.d_pool = nn.ParameterList(
                [nn.Parameter(torch.zeros((pool_size, rank))) for _ in range(2)]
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

        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        for i in range(2):
            for p in range(self.pool_size):
                nn.init.zeros_(self.b_pool[i][p])
                nn.init.constant_(self.d_pool[i][p], self.d_init)

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, module: nn.Linear, input: torch.Tensor):
        self.reduce_sim = 0
        b, n, c = input.shape
        if self.embed_key == 'mean':
            input_key = torch.mean(input, dim=1)
        elif self.embed_key == 'max':
            input_key = torch.max(input, dim=1)[0]
        elif self.embed_key == 'mean_max':
            input_key = torch.max(input, dim=1)[0] + 2 * torch.mean(input, dim=1)
        elif self.embed_key == 'random':
            input_key = torch.randn(b, c).to(input.device)
        elif self.embed_key == 'oracle':
            input_key = torch.zeros(b, c).to(input.device)
        else:
            raise NotImplementedError

        pool_keys_norm = self.l2_normalize(self.pool_keys, dim=1)
        input_key_norm = self.l2_normalize(input_key, dim=1)

        similarity = torch.matmul(input_key_norm, pool_keys_norm.T)
        _, idxs = torch.topk(similarity, self.top_k, dim=1)
        # if embed_key is oracle select always the key of the current task
        if self.embed_key == 'oracle':
            idxs = torch.zeros_like(idxs)
            idxs[:, 0] = self.current_task

        if self.batchwise:
            prompt_id, id_counts = torch.unique(idxs, return_counts=True, sorted=True)
            _, major_idx = torch.topk(id_counts, k=self.top_k)  # top_k
            major_id = prompt_id[major_idx]  # top_k
            idxs = major_id.expand(input.shape[0], -1)

            weight = torch.zeros_like(module.weight)
            for k in range(self.top_k):
                lora_A = [self.lora_A.squeeze(0) for i in range(2)]
                lora_B = [self.lora_B.squeeze(0) for i in range(2)]
                vera_b = [self.b_pool[i][major_id[k]].squeeze(0) for i in range(2)]
                vera_d = [self.d_pool[i][major_id[k]].squeeze(0) for i in range(2)]

                items = zip(self.scale, lora_A, lora_B, vera_b, vera_d)
                w = torch.cat([s(torch.diag(b) @ B @ torch.diag(d) @ A) for s, A, B, b, d in items], dim=0)
                zeros = torch.zeros_like(module.weight)[: -w.shape[0]]
                w = torch.cat([zeros, w], dim=0)
                weight += w

            output = F.linear(input, module.weight + weight, module.bias)
        else:
            weight = torch.zeros(b, *module.weight.shape).to(input.device)
            for k in range(self.top_k):
                lora_A = [self.lora_A.squeeze(0) for i in range(2)]
                lora_B = [self.lora_B.squeeze(0) for i in range(2)]
                vera_b = [self.b_pool[i][idxs[:, k]].squeeze(0) for i in range(2)]
                vera_d = [self.d_pool[i][idxs[:, k]].squeeze(0) for i in range(2)]

                items = zip(self.scale, lora_A, lora_B, vera_b, vera_d)
                w = torch.cat([s(torch.diag(b) @ B @ torch.diag(d) @ A) for s, A, B, b, d in items], dim=1)
                zeros = torch.zeros_like(weight)[:, : -w.shape[1]]
                w = torch.cat([zeros, w], dim=1)
                weight += w

            # TODO: find a more efficient way to do this
            output = torch.zeros(b, n, c*3).to(input.device)
            for i, x in enumerate(input):
                output[i] = F.linear(x, module.weight + weight[i], module.bias)

        batched_key_norm = pool_keys_norm[idxs]
        input_key_norm = input_key_norm.unsqueeze(1)  # B, 1, C
        sim = batched_key_norm * input_key_norm  # B, top_k, C
        self.reduce_sim += torch.sum(sim) / b  # Scalar
        return output