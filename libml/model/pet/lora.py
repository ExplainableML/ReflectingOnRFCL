# -*- coding: utf-8 -*-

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
        embed_key: str = "input",
        rank: Union[int, Tuple[int]] = 5,
        scale: Union[None, float, Tuple[float, float]] = None,
        batchwise: bool = False,
    ):
        super().__init__()

        assert rank > 0

        self.pool_size = pool_size
        self.use_key = use_key
        self.top_k = top_k
        self.embed_key = embed_key
        self.current_task = 0
        self.batchwise = batchwise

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
            assert self.top_k == 1
            if isinstance(self.current_task, int):
                idxs = torch.zeros_like(idxs)
                idxs[:, 0] = self.current_task
            else:
                idxs = self.current_task.unsqueeze(1).long()
                if idxs.shape[0] != input.shape[0]:
                    idxs = torch.cat([idxs, torch.zeros(input.shape[0]-idxs.shape[0], 1).long().to(idxs.device)], dim=0)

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
            weight = torch.zeros(b, *module.weight.shape).to(input.device)
            for k in range(self.top_k):
                lora_A = [self.A_pool[i][idxs[:, k]].squeeze(0) for i in range(2)]
                lora_B = [self.B_pool[i][idxs[:, k]].squeeze(0) for i in range(2)]

                items = zip(self.scale, lora_A, lora_B)
                w = torch.cat([s(B @ A) for s, A, B in items], dim=1)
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