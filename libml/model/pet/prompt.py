# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import mahalanobis
import torch
import torch.nn as nn
import copy

from ..misc.scaler import Scaler


class Prompt(nn.Module):
    def __init__(
        self,
        length: int = 5,
        dim: int = 512,
        position: int = 0,
        reducible: bool = False,
        scale: Optional[float] = 1.0,
    ):
        super().__init__()

        self.length = length
        self.dim = dim
        self.position = position
        self.reducible = reducible

        tokens = nn.Parameter(torch.zeros(length, dim))
        self.register_parameter("tokens", tokens)
        nn.init.uniform_(self.tokens.data, 0, 0.01)

        self.scaler = Scaler(scale)

    def forward(self, x: torch.Tensor):
        assert x.shape[-1] == self.dim

        tokens = self.scaler(self.tokens).expand(x.shape[0], -1, -1)
        if self.position > 0:
            x1, x2 = x[:, : self.position], x[:, self.position :]
            return torch.cat([x1, tokens, x2], dim=1)
        return torch.cat([tokens, x], dim=1)

    def reduce(self, x: torch.Tensor):
        if not self.reducible:
            return x

        if self.position > 0:
            x1, x2 = x[:, : self.position], x[:, self.position + self.length :]
            return torch.cat([x1, x2], dim=1)
        return x[:, self.length :]

    def extra_repr(self):
        tpl = "length={}, dim={}, position={}, reducible={}"
        return tpl.format(self.length, self.dim, self.position, self.reducible)


class PromptGenerator(nn.Module):
    def __init__(
        self,
        length: int = 5,
        dim: int = 512,
        position: int = 1,
        reducible: bool = False,
        scale: Optional[float] = 1.0,
        gen_mode: str = "avg",
    ):
        super().__init__()

        self.length = length
        self.dim = dim
        self.position = position
        self.reducible = reducible

        self.tokens = torch.zeros(length, dim)

        self.scaler = Scaler(scale)

    def forward(self, x: torch.Tensor):
        assert x.shape[-1] == self.dim

        tokens = self.scaler(self.tokens).expand(x.shape[0], -1, -1)
        if self.position > 0:
            x1, x2 = x[:, : self.position], x[:, self.position:]
            return torch.cat([x1, tokens, x2], dim=1)
        return torch.cat([tokens, x], dim=1)

    def reduce(self, x: torch.Tensor):
        if not self.reducible:
            return x

        if self.position > 0:
            x1, x2 = x[:, : self.position], x[:, self.position + self.length:]
            return torch.cat([x1, x2], dim=1)
        return x[:, self.length:]

    def extra_repr(self):
        tpl = "length={}, dim={}, position={}, reducible={}"
        return tpl.format(self.length, self.dim, self.position, self.reducible)


class PromptL2P(nn.Module):
    def __init__(self, length=5, embed_dim=768, prompt_init='uniform', prompt_pos='start', prompt_noise=0,
                 load_prompt=False, patch_prompt=False):
        super().__init__()

        self.length = length
        self.embed_dim = embed_dim
        self.prompt_init = prompt_init
        self.prompt_position = prompt_pos
        self.prompt_noise = prompt_noise
        self.patch_prompt = patch_prompt

        if patch_prompt:
            assert length == 1
            prompt_shape = (3, 16, 16)
        elif length >= 1:
            prompt_shape = (length, embed_dim)
        else:
            prompt_shape = (1, int(embed_dim*length))
        if prompt_init == 'zero':
            self.prompt = nn.Parameter(torch.zeros(prompt_shape))
        if prompt_init == 'normal':
            self.prompt = nn.Parameter(torch.zeros(prompt_shape))
            nn.init.normal_(self.prompt, mean=0, std=1 / math.sqrt(embed_dim))
        elif prompt_init == 'uniform':
            self.prompt = nn.Parameter(torch.randn(prompt_shape))
            nn.init.uniform_(self.prompt, -1, 1)

        if length < 1:
            self.prompt_pad = nn.Parameter(torch.zeros((1, embed_dim-int(embed_dim*length))))
            nn.init.uniform_(self.prompt_pad, -1, 1)
            self.prompt_pad.requires_grad = False
            self.prompt_proj = None
            #self.prompt_proj = nn.Linear(int(embed_dim*length), embed_dim)
            #for param in self.prompt_proj.parameters():
            #    param.requires_grad = False
        else:
            self.prompt_proj = None
            self.prompt_pad = None

        if load_prompt:
            assert length == 1
            self.avg_patches = torch.load(f'./data/cifar100/cifar_10task_patch_embs.pth')

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, prompt_mask=None, cls_features=None, patch_emb=None):
        out = dict()

        if self.patch_prompt:
            assert patch_emb is not None
            prompt_patch = self.prompt.unsqueeze(0)
            prompt = patch_emb.proj(prompt_patch)
            prompt = prompt.flatten(2).transpose(1, 2)
            residual = prompt_patch.view(prompt.shape)
            prompt = prompt + residual
            batched_prompt = prompt.expand(x_embed.shape[0], -1, -1)
        elif self.prompt_proj is not None:
            prompt = self.prompt_proj(self.prompt)
        elif self.prompt_pad is not None:
            prompt = torch.cat([self.prompt, self.prompt_pad], dim=1)
        else:
            prompt = self.prompt
        if not self.patch_prompt:
            batched_prompt = prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1)
        if self.prompt_noise > 0 and self.prompt.requires_grad:
            noise = torch.randn_like(batched_prompt) * self.prompt_noise
            batched_prompt = batched_prompt + noise

        # The input with the prompt concatenated to the front. [B, prompt+token, C]
        out['total_prompt_len'] = batched_prompt.shape[1]
        if self.prompt_position == 'start':
            out['prompted_embedding'] = torch.cat([batched_prompt, x_embed], dim=1)
        elif self.prompt_position == 'end':
            out['prompted_embedding'] = torch.cat([x_embed, batched_prompt], dim=1)
        elif self.prompt_position == 'add':
            assert self.length == 1
            out['prompted_embedding'] = x_embed + self.prompt.squeeze(0)
        else:
            raise NotImplementedError

        return out

    def reduce(self, x: torch.Tensor):
        return x


class PromptEMA(PromptL2P):
    def __init__(self, length=5, embed_dim=768, prompt_init='uniform', prompt_pos='start', prompt_noise=0,
                 load_prompt=False, patch_prompt=False, ema_decay=0.99):
        super().__init__(length, embed_dim, prompt_init, prompt_pos, prompt_noise,
                 load_prompt, patch_prompt)
        self.mode_train = True
        self.ema_decay = ema_decay
        self.ema_prompt = self.prompt.clone().detach()

    def interpolate(self):
        self.ema_prompt = self.ema_decay * self.ema_prompt.to(self.prompt.device) + (1 - self.ema_decay) * self.prompt

    def forward(self, x_embed, prompt_mask=None, cls_features=None, patch_emb=None):
        out = dict()

        if self.patch_prompt:
            assert patch_emb is not None
            prompt_patch = self.prompt.unsqueeze(0) if self.mode_train else self.ema_prompt.unsqueeze(0)
            prompt = patch_emb.proj(prompt_patch)
            prompt = prompt.flatten(2).transpose(1, 2)
            residual = prompt_patch.view(prompt.shape)
            prompt = prompt + residual
            batched_prompt = prompt.expand(x_embed.shape[0], -1, -1)
        elif self.prompt_proj is not None:
            prompt = self.prompt_proj(self.prompt) if self.mode_train else self.prompt_proj(self.ema_prompt)
        elif self.prompt_pad is not None:
            prompt = torch.cat([self.prompt, self.prompt_pad], dim=1) if self.mode_train else torch.cat([self.ema_prompt, self.prompt_pad], dim=1)
        else:
            prompt = self.prompt if self.mode_train else self.ema_prompt
        if not self.patch_prompt:
            batched_prompt = prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1)
        if self.prompt_noise > 0 and self.prompt.requires_grad:
            noise = torch.randn_like(batched_prompt) * self.prompt_noise
            batched_prompt = batched_prompt + noise

        # The input with the prompt concatenated to the front. [B, prompt+token, C]
        out['total_prompt_len'] = batched_prompt.shape[1]
        if self.prompt_position == 'start':
            out['prompted_embedding'] = torch.cat([batched_prompt, x_embed], dim=1)
        elif self.prompt_position == 'end':
            out['prompted_embedding'] = torch.cat([x_embed, batched_prompt], dim=1)
        elif self.prompt_position == 'add':
            assert self.length == 1
            out['prompted_embedding'] = x_embed + self.prompt.squeeze(0) if self.mode_train else x_embed + self.ema_prompt.squeeze(0)
        else:
            raise NotImplementedError

        return out


class PromptFlex(nn.Module):
    def __init__(self, length=5, embed_dim=768, prompt_init='uniform', prompt_pos='start', prompt_agg='avg',
                 freeze_old=False, prompt_noise=0):
        super().__init__()

        self.length = length
        self.embed_dim = embed_dim
        self.prompt_init = prompt_init
        self.prompt_position = prompt_pos
        self.prompt_agg = prompt_agg
        self.mode_train = True
        self.freeze_old = freeze_old
        self.prompt_noise = prompt_noise
        self.alpha = 0.1  # decay for exp avg aggregation
        self.current_labels = None

        self.prompt = nn.ParameterList()
        if prompt_agg == 'stack':
            base_prompt = nn.Parameter(torch.zeros((length, embed_dim)))
            nn.init.uniform_(base_prompt, -1, 1)
            self.base_prompt = base_prompt.detach()
        else:
            self.base_prompt = None

    def add_prompt(self):
        prompt_shape = (self.length, self.embed_dim)
        if self.prompt_init == 'zero':
            self.prompt.append(nn.Parameter(torch.zeros(prompt_shape)))
        elif self.prompt_init == 'uniform':
            self.prompt.append(nn.Parameter(torch.randn(prompt_shape)))
            nn.init.uniform_(self.prompt[-1], -1, 1)

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, prompt_mask=None, cls_features=None):
        out = dict()

        if self.mode_train:
            if self.prompt_agg == 'stack':
                assert self.base_prompt is not None
                prompt = self.base_prompt.clone()
                prompt[len(self.prompt) - 1, :] = self.prompt[-1][len(self.prompt) - 1, :]
            elif self.prompt_agg == 'concat':
                if self.freeze_old and len(self.prompt) > 1:
                    task_prompts = [p.detach() if i < len(self.prompt) - 1 else p for i, p in enumerate(self.prompt)]
                else:
                    task_prompts = [p for p in self.prompt]
                prompt = torch.cat(task_prompts, dim=0)
            else:
                prompt = self.prompt[-1]
        else:
            if self.prompt_agg == 'avg':
                task_prompts = [p for p in self.prompt]
                prompt = torch.stack(task_prompts).mean(dim=0)
            elif self.prompt_agg.startswith('wavg'):
                num_tasks = len(self.prompt)
                if self.prompt_agg.endswith('lin'):
                    num_tasks += 1
                    weights = [((num_tasks - i) / sum(range(1, num_tasks + 1))) for i in range(1, num_tasks + 1)]
                    weights = weights[:-1]
                elif self.prompt_agg.endswith('exp'):
                    weights = [math.exp(-self.alpha * i) for i in range(1, num_tasks + 1)]
                    weights = [w / sum(weights) for w in weights]
                else:
                    raise NotImplementedError
                task_prompts = [self.prompt[i] * weights[i] for i in range(len(self.prompt))]
                prompt = torch.stack(task_prompts).sum(dim=0)
            elif self.prompt_agg == 'stack':
                prompt = self.base_prompt.clone()
                for i in range(len(self.prompt)):
                    prompt[i, :] = self.prompt[i][i, :]
            elif self.prompt_agg == 'concat':
                task_prompts = [p for p in self.prompt]
                prompt = torch.cat(task_prompts, dim=0)
            elif self.prompt_agg == 'oracle':
                task_prompts = torch.stack([p for p in self.prompt])
                tasks = self.current_labels // 10
                prompt = task_prompts[tasks]
            else:
                raise NotImplementedError
        if len(prompt.shape) == 3:
            batched_prompt = prompt
        else:
            batched_prompt = prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1).to(x_embed.device)
        if self.prompt_noise > 0 and self.prompt[-1].requires_grad:
            noise = torch.randn_like(batched_prompt) * self.prompt_noise
            batched_prompt = batched_prompt + noise

        # The input with the prompt concatenated to the front. [B, prompt+token, C]
        out['total_prompt_len'] = batched_prompt.shape[1]
        if self.prompt_position == 'start':
            out['prompted_embedding'] = torch.cat([batched_prompt, x_embed], dim=1)
        elif self.prompt_position == 'end':
            out['prompted_embedding'] = torch.cat([x_embed, batched_prompt], dim=1)
        else:
            raise NotImplementedError

        return out

    def reduce(self, x: torch.Tensor):
        return x


class PromptPool(nn.Module):
    def __init__(self, length=5, embed_dim=768, embedding_key='mean', prompt_init='uniform', prompt_pool=False,
                 prompt_key=False, pool_size=None, top_k=None, batchwise_prompt=False, prompt_key_init='uniform', add_query=False):
        super().__init__()

        self.length = length
        self.embed_dim = embed_dim
        self.prompt_pool = prompt_pool
        self.embedding_key = embedding_key
        self.prompt_init = prompt_init
        self.prompt_key = prompt_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt
        self.add_query = add_query
        self.current_labels = None

        if self.prompt_pool:
            prompt_pool_shape = (pool_size, length, embed_dim)
            if prompt_init == 'zero':
                self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
            elif prompt_init == 'uniform':
                self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                nn.init.uniform_(self.prompt, -1, 1)

        # if using learnable prompt keys
        if prompt_key:
            key_shape = (pool_size, embed_dim)
            if prompt_key_init == 'zero':
                self.prompt_key = nn.Parameter(torch.zeros(key_shape))
            elif prompt_key_init == 'uniform':
                self.prompt_key = nn.Parameter(torch.randn(key_shape))
                nn.init.uniform_(self.prompt_key, -1, 1)
        else:
            # else use mean of prompt as key
            # only compatible with prompt, not prefix
            prompt_mean = torch.mean(self.prompt, dim=1)
            self.prompt_key = prompt_mean

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def prune(self, pct, mode='random'):
        if self.pool_size is not None:
            num_to_keep = int(self.pool_size * (1-pct))
            if mode == 'random':
                if num_to_keep > 0:
                    idx = torch.randperm(self.pool_size)[:num_to_keep]
                    print(f'Pruning {self.pool_size - num_to_keep} prompts')
                    print(f'Keeping prompts {idx}')
                    self.prompt = nn.Parameter(self.prompt[idx])
                    self.prompt_key = nn.Parameter(self.prompt_key[idx])
                    self.pool_size = num_to_keep
            else:
                raise NotImplementedError

    def forward(self, x_embed, prompt_mask=None, cls_features=None):
        out = dict()
        if self.prompt_pool:
            if self.embedding_key == 'mean':
                x_embed_mean = torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'max':
                x_embed_mean = torch.max(x_embed, dim=1)[0]
            elif self.embedding_key == 'mean_max':
                x_embed_mean = torch.max(x_embed, dim=1)[0] + 2 * torch.mean(x_embed, dim=1)
            elif self.embedding_key in ['fixed', 'random', 'oracle']:
                x_embed_mean = torch.zeros_like(cls_features)
            elif self.embedding_key == 'cls':
                if cls_features is None:
                    x_embed_mean = torch.max(x_embed, dim=1)[0]  # B, C
                else:
                    x_embed_mean = cls_features
            else:
                raise NotImplementedError("Not supported way of calculating embedding keys!")

            prompt_norm = self.l2_normalize(self.prompt_key, dim=1)  # Pool_size, C
            x_embed_norm = self.l2_normalize(x_embed_mean, dim=1)  # B, C

            similarity = torch.matmul(x_embed_norm, prompt_norm.t())  # B, Pool_size

            if prompt_mask is None:
                _, idx = torch.topk(similarity, k=self.top_k, dim=1)  # B, top_k
                if self.batchwise_prompt:
                    prompt_id, id_counts = torch.unique(idx, return_counts=True, sorted=True)
                    # In jnp.unique, when the 'size' is specified and there are fewer than the indicated number of elements,
                    # the remaining elements will be filled with 'fill_value', the default is the minimum value along the specified dimension.
                    # Unless dimension is specified, this will be flattend if it is not already 1D.
                    if prompt_id.shape[0] < self.pool_size:
                        prompt_id = torch.cat([prompt_id, torch.full((self.pool_size - prompt_id.shape[0],),
                                                                     torch.min(idx.flatten()),
                                                                     device=prompt_id.device)])
                        id_counts = torch.cat(
                            [id_counts, torch.full((self.pool_size - id_counts.shape[0],), 0, device=id_counts.device)])
                    _, major_idx = torch.topk(id_counts, k=self.top_k)  # top_k
                    major_prompt_id = prompt_id[major_idx]  # top_k
                    # expand to batch
                    idx = major_prompt_id.expand(x_embed.shape[0], -1)  # B, top_k
            else:
                idx = prompt_mask  # B, top_k

            if self.embedding_key == 'fixed':
                assert self.pool_size == self.top_k
                idx = torch.zeros_like(idx)
                idx += torch.arange(self.top_k, device=idx.device)
            elif self.embedding_key == 'random':
                idx = torch.randint(self.pool_size, (x_embed.shape[0], self.top_k), device=idx.device)
            elif self.embedding_key == 'oracle':
                idx = torch.zeros_like(idx)
                idx += torch.tensor([get_cifar100_groups(2)[l.item()] for l in self.current_labels], device=idx.device).unsqueeze(1)

            batched_prompt_raw = self.prompt[idx]  # B, top_k, length, C
            batch_size, top_k, length, c = batched_prompt_raw.shape
            batched_prompt = batched_prompt_raw.reshape(batch_size, top_k * length, c)  # B, top_k * length, C

            out['prompt_idx'] = idx

            # Debugging, return sim as well
            out['prompt_norm'] = prompt_norm
            out['x_embed_norm'] = x_embed_norm
            out['similarity'] = similarity

            # Put pull_constraint loss calculation inside
            batched_key_norm = prompt_norm[idx]  # B, top_k, C
            out['selected_key'] = batched_key_norm
            x_embed_norm = x_embed_norm.unsqueeze(1)  # B, 1, C
            sim = batched_key_norm * x_embed_norm  # B, top_k, C
            reduce_sim = torch.sum(sim) / x_embed.shape[0]  # Scalar

            out['reduce_sim'] = reduce_sim
        else:
            if self.prompt_init == 'zero':
                self.prompt = nn.Parameter(torch.zeros(self.length, self.embed_dim))
            elif self.prompt_init == 'uniform':
                self.prompt = nn.Parameter(torch.randn(self.length, self.embed_dim))
                nn.init.uniform_(self.prompt)
            batched_prompt = self.prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1)

        # The input with the prompt concatenated to the front. [B, prompt+token, C]
        out['total_prompt_len'] = batched_prompt.shape[1]
        if self.add_query:
            out['prompted_embedding'] = torch.cat([x_embed_mean.unsqueeze(dim=1), batched_prompt, x_embed], dim=1)
        else:
            out['prompted_embedding'] = torch.cat([batched_prompt, x_embed], dim=1)

        return out

    def reduce(self, x: torch.Tensor):
        return x


class EPrompt(nn.Module):
    def __init__(self, length=5, embed_dim=768, embedding_key='mean', prompt_init='uniform', prompt_pool=False,
                 prompt_key=False, pool_size=None, top_k=None, batchwise_prompt=False, prompt_key_init='uniform',
                 num_layers=1, use_prefix_tune_for_e_prompt=False, num_heads=-1, same_key_value=False, ):
        super().__init__()

        self.length = length
        self.prompt_pool = prompt_pool
        self.embedding_key = embedding_key
        self.prompt_init = prompt_init
        self.prompt_key = prompt_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt
        self.num_layers = num_layers
        self.use_prefix_tune_for_e_prompt = use_prefix_tune_for_e_prompt
        self.num_heads = num_heads
        self.same_key_value = same_key_value

        if self.prompt_pool:
            # user prefix style
            if self.use_prefix_tune_for_e_prompt:
                assert embed_dim % self.num_heads == 0
                if self.same_key_value:
                    prompt_pool_shape = (self.num_layers, 1, self.pool_size, self.length,
                                         self.num_heads, embed_dim // self.num_heads)

                    if prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                        nn.init.uniform_(self.prompt, -1, 1)
                    self.prompt = self.prompt.repeat(1, 2, 1, 1, 1, 1)
                else:
                    prompt_pool_shape = (self.num_layers, 2, self.pool_size, self.length,
                                         self.num_heads, embed_dim // self.num_heads)
                    if prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(
                            prompt_pool_shape))  # num_layers, 2, pool_size, length, num_heads, embed_dim // num_heads
                        nn.init.uniform_(self.prompt, -1, 1)
            else:
                prompt_pool_shape = (self.num_layers, self.pool_size, self.length, embed_dim)
                if prompt_init == 'zero':
                    self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                elif prompt_init == 'uniform':
                    self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                    nn.init.uniform_(self.prompt, -1, 1)

        # if using learnable prompt keys
        if prompt_key:
            key_shape = (pool_size, embed_dim)
            if prompt_key_init == 'zero':
                self.prompt_key = nn.Parameter(torch.zeros(key_shape))
            elif prompt_key_init == 'uniform':
                self.prompt_key = nn.Parameter(torch.randn(key_shape))
                nn.init.uniform_(self.prompt_key, -1, 1)
        else:
            # else use mean of prompt as key
            # only compatible with prompt, not prefix
            prompt_mean = torch.mean(self.prompt, dim=[0, 2])
            self.prompt_key = prompt_mean

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, prompt_mask=None, cls_features=None):
        out = dict()
        if self.prompt_pool:
            if self.embedding_key == 'mean':
                x_embed_mean = torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'max':
                x_embed_mean = torch.max(x_embed, dim=1)[0]
            elif self.embedding_key == 'mean_max':
                x_embed_mean = torch.max(x_embed, dim=1)[0] + 2 * torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'cls':
                if cls_features is None:
                    x_embed_mean = torch.max(x_embed, dim=1)[0]  # B, C
                else:
                    x_embed_mean = cls_features
            elif self.embedding_key in ['fixed', 'random', 'oracle']:
                x_embed_mean = torch.zeros_like(cls_features)
            else:
                raise NotImplementedError("Not supported way of calculating embedding keys!")

            prompt_key_norm = self.l2_normalize(self.prompt_key, dim=-1)  # Pool_size, C
            x_embed_norm = self.l2_normalize(x_embed_mean, dim=-1)  # B, C

            similarity = torch.matmul(prompt_key_norm, x_embed_norm.t())  # pool_size, B or Pool_size, #class, B
            similarity = similarity.t()  # B, pool_size

            (similarity_top_k, idx) = torch.topk(similarity, k=self.top_k, dim=1)  # B, top_k
            out['similarity'] = similarity
            if self.embedding_key == 'random':
                idx = torch.randint(self.pool_size, (x_embed.shape[0], self.top_k), device=idx.device)

            if self.batchwise_prompt:
                prompt_id, id_counts = torch.unique(idx, return_counts=True, sorted=True)
                # In jnp.unique, when the 'size' is specified and there are fewer than the indicated number of elements,
                # the remaining elements will be filled with 'fill_value', the default is the minimum value along the specified dimension.
                # Unless dimension is specified, this will be flattend if it is not already 1D.
                if prompt_id.shape[0] < self.pool_size:
                    prompt_id = torch.cat([prompt_id,
                                           torch.full((self.pool_size - prompt_id.shape[0],), torch.min(idx.flatten()),
                                                      device=prompt_id.device)])
                    id_counts = torch.cat(
                        [id_counts, torch.full((self.pool_size - id_counts.shape[0],), 0, device=id_counts.device)])
                _, major_idx = torch.topk(id_counts, k=self.top_k)  # top_k
                major_prompt_id = prompt_id[major_idx]  # top_k
                # expand to batch
                idx = major_prompt_id.expand(x_embed.shape[0], -1).contiguous()  # B, top_k

            if prompt_mask is not None:
                idx = prompt_mask  # B, top_k

            out['prompt_idx'] = idx
            if self.use_prefix_tune_for_e_prompt:
                batched_prompt_raw = self.prompt[:, :, idx]  # num_layers, B, top_k, length, C
                num_layers, dual, batch_size, top_k, length, num_heads, heads_embed_dim = batched_prompt_raw.shape
                batched_prompt = batched_prompt_raw.reshape(
                    num_layers, batch_size, dual, top_k * length, num_heads, heads_embed_dim
                )
            else:
                batched_prompt_raw = self.prompt[:, idx]
                num_layers, batch_size, top_k, length, embed_dim = batched_prompt_raw.shape
                batched_prompt = batched_prompt_raw.reshape(
                    num_layers, batch_size, top_k * length, embed_dim
                )

            batched_key_norm = prompt_key_norm[idx]  # B, top_k, C

            out['selected_key'] = batched_key_norm
            out['prompt_key_norm'] = prompt_key_norm
            out['x_embed_norm'] = x_embed_norm

            # Put pull_constraint loss calculation inside
            x_embed_norm = x_embed_norm.unsqueeze(1)  # B, 1, C
            sim = batched_key_norm * x_embed_norm  # B, top_k, C
            reduce_sim = torch.sum(sim) / x_embed.shape[0]  # Scalar

            out['reduce_sim'] = reduce_sim
        else:
            # user prefix style
            if self.use_prefix_tune_for_e_prompt:
                assert embed_dim % self.num_heads == 0
                if self.same_key_value:
                    prompt_pool_shape = (self.num_layers, 1, self.length,
                                         self.num_heads, embed_dim // self.num_heads)
                    if self.prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif self.prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                        nn.init.uniform_(self.prompt, -1, 1)
                    self.prompt = self.prompt.repeat(1, 2, 1, 1, 1)
                else:
                    prompt_pool_shape = (self.num_layers, 2, self.length,
                                         self.num_heads, embed_dim // self.num_heads)
                    if self.prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif self.prompt_init == 'uniform':
                        self.prompt = nn.Parameter(
                            torch.randn(prompt_pool_shape))  # num_layers, 2, length, num_heads, embed_dim // num_heads
                        nn.init.uniform_(self.prompt, -1, 1)
                batched_prompt = self.prompt.unsqueeze(0).expand(-1, x_embed.shape[0], -1, -1, -1)
            else:
                prompt_pool_shape = (self.num_layers, self.length, embed_dim)
                if self.prompt_init == 'zero':
                    self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                elif self.prompt_init == 'uniform':
                    self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                    nn.init.uniform_(self.prompt, -1, 1)
                batched_prompt = self.prompt.unsqueeze(0).expand(-1, x_embed.shape[0], -1, -1)

        out['batched_prompt'] = batched_prompt

        return out


class PromptPoolLLS(nn.Module):
    def __init__(self, embed_dim=768, num_patches=196, proj_dim=64, prompt_init='zero', prompt_mode='add', prompt_len=1,
                 num_increment_classes=10,
                 embedding_key='lls', projection='linear', temperature=1e3, use_stats=True, freeze_old=True, top_k='all',
                 patch_wise_prompt=False, patch_wise_stats=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.proj_dim = proj_dim
        self.prompt_init = prompt_init
        self.prompt_mode = prompt_mode
        self.prompt_len = prompt_len
        self.embedding_key = embedding_key
        self.temperature = temperature
        self.use_stats = use_stats
        self.freeze_old = freeze_old
        self.current_labels = None
        self.current_task = None
        self.num_increment_classes = num_increment_classes
        self.top_k = top_k
        self.patch_wise_prompt = patch_wise_prompt
        self.patch_wise_stats = patch_wise_stats
        self.last_class = 0

        self.class_patch_embeddings = None
        self.class_counts = None
        self.stats_mean = None
        self.stats_cov = None
        self.stats_inv_cov = None
        self.prompt_pool = None
        if projection == 'linear':
            self.projectors = nn.Linear(embed_dim, proj_dim, bias=False)
            for param in self.projectors.parameters():
                param.requires_grad = False
        elif projection is None:
            assert proj_dim == embed_dim
            self.projectors = nn.Identity()
        else:
            raise NotImplementedError
        if embedding_key.endswith('oracle'):
            self.oracle_sims = torch.load('data/cifar100_class_sim.pt')
        if self.prompt_mode == 'prepend':
            assert self.top_k != 'all' and self.patch_wise_stats is False and self.patch_wise_prompt is False

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def init_stats(self):
        num_patches = self.num_patches if self.patch_wise_stats else 1
        if self.stats_mean is None and self.stats_cov is None and self.class_counts is None and self.class_patch_embeddings is None:
            self.stats_mean = torch.zeros(self.num_increment_classes, num_patches, self.proj_dim)
            self.stats_cov = torch.zeros(self.num_increment_classes, num_patches, self.proj_dim, self.proj_dim)
            self.stats_inv_cov = torch.zeros(self.num_increment_classes, num_patches, self.proj_dim, self.proj_dim)
            self.class_counts = torch.zeros(self.num_increment_classes, num_patches)
            self.class_patch_embeddings = {c: None for c in range(self.num_increment_classes)}
        else:
            self.stats_mean = torch.cat([self.stats_mean,
                                         torch.zeros(self.num_increment_classes, num_patches, self.proj_dim, device=self.stats_mean.device)])
            self.stats_cov = torch.cat([self.stats_cov,
                                        torch.zeros(self.num_increment_classes, num_patches, self.proj_dim, self.proj_dim, device=self.stats_cov.device)])
            self.stats_inv_cov = torch.cat([self.stats_inv_cov,
                                        torch.zeros(self.num_increment_classes, num_patches, self.proj_dim, self.proj_dim, device=self.stats_cov.device)])
            self.class_counts = torch.cat([self.class_counts,
                                           torch.zeros(self.num_increment_classes, num_patches, device=self.class_counts.device)])
            for c in range(self.num_increment_classes):
                self.class_patch_embeddings = {c: None for c in range(self.last_class, self.num_increment_classes + self.last_class)}

    def init_prompt_pool(self):
        num_patches = self.num_patches if self.patch_wise_prompt else 1
        if self.prompt_mode == 'prepend':
            num_patches = self.prompt_len
        if self.prompt_init == 'zero':
            new_prompt_pool = nn.Parameter(torch.zeros(num_patches, self.num_increment_classes, self.embed_dim))
        elif self.prompt_init == 'uniform':
            new_prompt_pool = nn.Parameter(torch.randn(num_patches, self.num_increment_classes, self.embed_dim))
            nn.init.uniform_(new_prompt_pool, -1, 1)
        elif self.prompt_init == 'zero_mean':
            new_prompt_pool = nn.Parameter(torch.zeros(num_patches, self.num_increment_classes, self.embed_dim))
            nn.init.normal_(new_prompt_pool, mean=0.0, std=0.01)
        else:
            raise NotImplementedError
        if self.prompt_pool is None:
            self.prompt_pool = nn.ParameterList([new_prompt_pool])
        else:
            if self.freeze_old:
                # freeze the old prompt pool
                self.prompt_pool[-1].requires_grad = False
            self.prompt_pool.append(new_prompt_pool)

    def setup_task(self):
        self.init_stats()
        self.init_prompt_pool()

    def update_stats(self, x_embed, targets):
        if not self.use_stats:
            return
        x_embed = self.projectors(x_embed)

        classes = torch.unique(targets)
        for c in classes:
            if c < self.last_class:
                continue
            patch_embeddings = x_embed[targets == c].cpu()
            if self.class_patch_embeddings[c.item()] is None:
                self.class_patch_embeddings[c.item()] = patch_embeddings
            else:
                self.class_patch_embeddings[c.item()] = torch.cat([self.class_patch_embeddings[c.item()], patch_embeddings], dim=0)

    def finalize_stats(self, epsilon=1e-5):
        if not self.use_stats:
            return
        for c in range(self.last_class, self.last_class + self.num_increment_classes):
            x_embed = self.class_patch_embeddings[c].to(self.prompt_pool[0].device)
            mean = torch.mean(x_embed, dim=0)
            N, L, C = x_embed.shape
            x = x_embed.view(N * L, C)
            means_expand = mean.unsqueeze(0).repeat(N, 1, 1)
            x = x - means_expand.view(N * L, C)
            cov = torch.bmm(x.unsqueeze(2), x.unsqueeze(1))
            cov += torch.eye(C).to(cov.device) * epsilon
            cholesky_factor = torch.linalg.cholesky(cov)
            inv_cov = torch.cholesky_inverse(cholesky_factor, upper=False)
            self.stats_mean[c] = mean if self.patch_wise_stats else mean.mean(dim=0).unsqueeze(0)
            self.stats_cov[c] = cov.view(N, L, C, C).mean(dim=0) if self.patch_wise_stats else cov.mean(dim=0).unsqueeze(0)
            self.stats_inv_cov[c] = inv_cov.view(N, L, C, C).mean(dim=0) if self.patch_wise_stats else inv_cov.mean(dim=0).unsqueeze(0)
        self.last_class += self.num_increment_classes

    def forward(self, x_embed, patch_features):
        out = dict()
        patch_features = self.projectors(patch_features)  # B, L, C
        B, L, C = x_embed.shape
        n_classes = self.stats_mean.shape[0]
        dist = torch.zeros(B, L, n_classes, device=x_embed.device)
        if self.use_stats and self.embedding_key.endswith('lls'):
            for c in range(n_classes):
                dist[:, :, c] = self.batch_mahalanobis(patch_features, c)
            dist = dist / self.temperature
            sim = torch.exp(-dist)
        elif self.embedding_key.endswith('oracle'):
            assert self.oracle_sims is not None and self.current_labels is not None
            all_sim = self.oracle_sims[:n_classes, :n_classes].unsqueeze(1).to(x_embed.device)
            sim = all_sim[self.current_labels, :, :]
        else:
            sim = torch.ones_like(dist)

        if self.embedding_key.startswith('masked'):
            assert self.current_labels is not None
            mask = torch.zeros_like(sim)
            task_ranges = torch.ceil((self.current_labels+1) / self.num_increment_classes) * self.num_increment_classes
            for r, task_range in enumerate(task_ranges):
                mask[r, :, :task_range.int()] = 1
            sim = sim * mask

        if self.top_k != 'all':
            assert isinstance(self.top_k, int)
            # set the similarities of all but the top k to 0
            top_k_sim, _ = torch.topk(sim, self.top_k, dim=2)
            sim[sim < top_k_sim[:, :, -1].unsqueeze(2)] = 0

        sim = sim / torch.sum(sim, dim=2).unsqueeze(2)  # B, L, n_classes
        out['sim'] = sim

        # Reshape parameters to (1, L, num_classes, C)
        prompts = torch.cat([param for param in self.prompt_pool], dim=1).unsqueeze(0)
        if self.prompt_mode == 'add':
            # Element-wise multiplication of distances with parameters
            weighted_prompts = sim.unsqueeze(-1) * prompts
            # Sum along the num_classes dimension to get the weighted combination
            prompt = torch.sum(weighted_prompts, dim=-2)
            prompted_x_embed = x_embed + prompt
        elif self.prompt_mode == 'prepend':
            _, top_idxs = torch.topk(sim.mean(1), self.top_k, dim=1)
            prompt = prompts.repeat(B, 1, 1, 1).transpose(1, 2)
            prompt = torch.gather(prompt, 1, top_idxs.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, prompt.shape[-2], prompt.shape[-1]))
            prompt = prompt.view(B, self.top_k * self.prompt_len, -1)
            prompted_x_embed = torch.cat([prompt, x_embed], dim=1)
        else:
            raise ValueError(f'Invalid prompt mode: {self.prompt_mode}')

        out['prompt'] = prompt

        if torch.isnan(prompted_x_embed).any():
            raise ValueError('NaN detected in prompted_x_embed')
        out['prompted_embedding'] = prompted_x_embed

        return out

    def reduce(self, x: torch.Tensor):
        return x

    def batch_mahalanobis(self, x_embed, c):
        if not self.patch_wise_stats:
            x_embed = x_embed.mean(dim=1).unsqueeze(1)

        B, L, C = x_embed.shape
        stats_mean = self.stats_mean[c].to(x_embed.device)
        stats_inv_cov = self.stats_inv_cov[c].to(x_embed.device)

        # Expand stats_mean and stats_cov to match the batch and patch dimensions
        stats_mean_expanded = stats_mean.unsqueeze(0).expand(B, -1, -1).contiguous().view(B * L, C)
        stats_inv_cov_expanded = stats_inv_cov.unsqueeze(0).expand(B, -1, -1, -1).contiguous().view(B * L, C, C)

        # Reshape x_embed to (B * L, C)
        x_embed_reshaped = x_embed.view(B * L, C)

        # Compute Mahalanobis distances
        delta = x_embed_reshaped - stats_mean_expanded
        m = torch.bmm(delta.unsqueeze(1), torch.bmm(stats_inv_cov_expanded, delta.unsqueeze(2))).squeeze(2).squeeze(1)

        # Reshape and normalize distances
        dist = torch.sqrt(m.view(B, L))

        # check for NaNs
        if torch.isnan(dist).any():
            raise ValueError('NaN detected in batch_mahalanobis')

        return dist


def compute_patch_mean_and_covariance(input_tensor):
    B, L, C = input_tensor.shape

    # Reshape the input tensor to (B * L, C)
    input_reshaped = input_tensor.view(B * L, C)

    # Compute the mean along the batch * patch dimension
    mean = torch.mean(input_reshaped, dim=0)

    # Center the data by subtracting the mean
    centered_data = input_reshaped - mean

    # Reshape centered data to (B, L, C)
    centered_data = centered_data.view(B, L, C)

    # Compute the covariance matrix for each patch
    cov_matrix = torch.zeros(L, C, C).to(input_tensor.device)
    for l in range(L):
        cov_matrix[l, :, :] = torch.mm(centered_data[:, l, :].t(), centered_data[:, l, :]) / (B - 1)

    return mean, cov_matrix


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


class CodaPrompt(nn.Module):
    def __init__(self, emb_d, n_tasks, prompt_len, pool_size, ortho_weight, key_dim=768):
        super().__init__()
        self.task_count = 0
        self.emb_d = emb_d
        self.key_d = key_dim
        self.n_tasks = n_tasks
        self._init_smart(emb_d, (prompt_len, pool_size, ortho_weight))

        # e prompt init
        for e in self.e_layers:
            # for model saving/loading simplicity, we init the full paramaters here
            # however, please note that we reinit the new components at each task
            # in the "spirit of continual learning", as we don't know how many tasks
            # we will encounter at the start of the task sequence
            #
            # in the original paper, we used ortho init at the start - this modification is more
            # fair in the spirit of continual learning and has little affect on performance
            e_l = self.e_p_length
            p = tensor_prompt(self.e_pool_size, e_l, emb_d)
            k = tensor_prompt(self.e_pool_size, self.key_d)
            a = tensor_prompt(self.e_pool_size, self.key_d)
            p = self.gram_schmidt(p)
            k = self.gram_schmidt(k)
            a = self.gram_schmidt(a)
            setattr(self, f'e_p_{e}', p)
            setattr(self, f'e_k_{e}', k)
            setattr(self, f'e_a_{e}', a)

    def _init_smart(self, emb_d, prompt_param):

        # prompt basic param
        self.e_pool_size = int(prompt_param[0])
        self.e_p_length = int(prompt_param[1])
        self.e_layers = [0, 1, 2, 3, 4]

        # strenth of ortho penalty
        self.ortho_mu = prompt_param[2]

    def process_task_count(self):
        self.task_count += 1

        # in the spirit of continual learning, we will reinit the new components
        # for the new task with Gram Schmidt
        #
        # in the original paper, we used ortho init at the start - this modification is more
        # fair in the spirit of continual learning and has little affect on performance
        #
        # code for this function is modified from:
        # https://github.com/legendongary/pytorch-gram-schmidt/blob/master/gram_schmidt.py
        for e in self.e_layers:
            K = getattr(self, f'e_k_{e}')
            A = getattr(self, f'e_a_{e}')
            P = getattr(self, f'e_p_{e}')
            k = self.gram_schmidt(K)
            a = self.gram_schmidt(A)
            p = self.gram_schmidt(P)
            setattr(self, f'e_p_{e}', p)
            setattr(self, f'e_k_{e}', k)
            setattr(self, f'e_a_{e}', a)

    # code for this function is modified from:
    # https://github.com/legendongary/pytorch-gram-schmidt/blob/master/gram_schmidt.py
    def gram_schmidt(self, vv):

        def projection(u, v):
            denominator = (u * u).sum()

            if denominator < 1e-8:
                return None
            else:
                return (v * u).sum() / denominator * u

        # check if the tensor is 3D and flatten the last two dimensions if necessary
        is_3d = len(vv.shape) == 3
        if is_3d:
            shape_2d = copy.deepcopy(vv.shape)
            vv = vv.view(vv.shape[0], -1)

        # swap rows and columns
        vv = vv.T

        # process matrix size
        nk = vv.size(1)
        uu = torch.zeros_like(vv, device=vv.device)

        # get starting point
        pt = int(self.e_pool_size / (self.n_tasks))
        s = int(self.task_count * pt)
        f = int((self.task_count + 1) * pt)
        if s > 0:
            uu[:, 0:s] = vv[:, 0:s].clone()
        for k in range(s, f):
            redo = True
            while redo:
                redo = False
                vk = torch.randn_like(vv[:, k]).to(vv.device)
                uk = 0
                for j in range(0, k):
                    if not redo:
                        uj = uu[:, j].clone()
                        proj = projection(uj, vk)
                        if proj is None:
                            redo = True
                            print('restarting!!!')
                        else:
                            uk = uk + proj
                if not redo: uu[:, k] = vk - uk
        for k in range(s, f):
            uk = uu[:, k].clone()
            uu[:, k] = uk / (uk.norm())

        # undo swapping of rows and columns
        uu = uu.T

        # return from 2D
        if is_3d:
            uu = uu.view(shape_2d)

        return torch.nn.Parameter(uu)

    def forward(self, x_querry, l, x_block, train=False, task_id=None):

        # e prompts
        e_valid = False
        if l in self.e_layers:
            e_valid = True
            B, C = x_querry.shape

            K = getattr(self, f'e_k_{l}')
            A = getattr(self, f'e_a_{l}')
            p = getattr(self, f'e_p_{l}')
            pt = int(self.e_pool_size / (self.n_tasks))
            s = int(self.task_count * pt)
            f = int((self.task_count + 1) * pt)

            # freeze/control past tasks
            if train:
                if self.task_count > 0:
                    K = torch.cat((K[:s].detach().clone(), K[s:f]), dim=0)
                    A = torch.cat((A[:s].detach().clone(), A[s:f]), dim=0)
                    p = torch.cat((p[:s].detach().clone(), p[s:f]), dim=0)
                else:
                    K = K[s:f]
                    A = A[s:f]
                    p = p[s:f]
            else:
                K = K[0:f]
                A = A[0:f]
                p = p[0:f]

            # with attention and cosine sim
            # (b x 1 x d) * soft([1 x k x d]) = (b x k x d) -> attention = k x d
            a_querry = torch.einsum('bd,kd->bkd', x_querry, A)
            # # (b x k x d) - [1 x k x d] = (b x k) -> key = k x d
            n_K = nn.functional.normalize(K, dim=1)
            q = nn.functional.normalize(a_querry, dim=2)
            aq_k = torch.einsum('bkd,kd->bk', q, n_K)
            # (b x 1 x k x 1) * [1 x plen x k x d] = (b x plen x d) -> prompt = plen x k x d
            P_ = torch.einsum('bk,kld->bld', aq_k, p)

            # select prompts
            i = int(self.e_p_length / 2)
            Ek = P_[:, :i, :]
            Ev = P_[:, i:, :]

            # ortho penalty
            if train and self.ortho_mu > 0:
                loss = ortho_penalty(K) * self.ortho_mu
                loss += ortho_penalty(A) * self.ortho_mu
                loss += ortho_penalty(p.view(p.shape[0], -1)) * self.ortho_mu
            else:
                loss = 0
        else:
            loss = 0

        # combine prompts for prefix tuning
        if e_valid:
            p_return = [Ek, Ev]
        else:
            p_return = None

        return p_return, loss, x_block

    def prune(self, pct, mode='random'):
        if self.e_pool_size is not None:
            num_to_keep = int(self.e_pool_size * (1 - pct))
            if mode == 'random':
                if num_to_keep > 0:
                    idx = torch.randperm(self.e_pool_size)[:num_to_keep]
                    print(f'Pruning {self.e_pool_size - num_to_keep} prompts')
                    print(f'Keeping prompts {idx}')
                    self.e_pool_size = num_to_keep
                    for e in self.e_layers:
                        K = getattr(self, f'e_k_{e}')
                        A = getattr(self, f'e_a_{e}')
                        P = getattr(self, f'e_p_{e}')
                        k = torch.nn.Parameter(K[idx])
                        a = torch.nn.Parameter(A[idx])
                        p = torch.nn.Parameter(P[idx])
                        setattr(self, f'e_p_{e}', p)
                        setattr(self, f'e_k_{e}', k)
                        setattr(self, f'e_a_{e}', a)
            else:
                raise NotImplementedError


class HideEPrompt(nn.Module):
    def __init__(self, length=5, embed_dim=768, embedding_key='mean', prompt_init='uniform', prompt_pool=False,
                 prompt_key=False, pool_size=None, top_k=None, batchwise_prompt=False, prompt_key_init='uniform',
                 num_layers=1, use_prefix_tune_for_e_prompt=False, num_heads=-1, same_key_value=False, ):
        super().__init__()

        self.length = length
        self.prompt_pool = prompt_pool
        self.embedding_key = embedding_key
        self.prompt_init = prompt_init
        self.prompt_key = prompt_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt
        self.num_layers = num_layers
        self.use_prefix_tune_for_e_prompt = use_prefix_tune_for_e_prompt
        self.num_heads = num_heads
        self.same_key_value = same_key_value

        if self.prompt_pool:
            # user prefix style
            if self.use_prefix_tune_for_e_prompt:
                assert embed_dim % self.num_heads == 0
                if self.same_key_value:
                    prompt_pool_shape = (self.num_layers, 1, self.pool_size, self.length,
                                         self.num_heads, embed_dim // self.num_heads)

                    if prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                        nn.init.uniform_(self.prompt, -1, 1)
                    self.prompt = self.prompt.repeat(1, 2, 1, 1, 1, 1)
                else:
                    prompt_pool_shape = (self.num_layers, 2, self.pool_size, self.length,
                                         self.num_heads, embed_dim // self.num_heads)
                    if prompt_init == 'zero':
                        self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                    elif prompt_init == 'uniform':
                        self.prompt = nn.Parameter(torch.randn(
                            prompt_pool_shape))  # num_layers, 2, pool_size, length, num_heads, embed_dim // num_heads
                        nn.init.uniform_(self.prompt, -1, 1)
            else:
                prompt_pool_shape = (
                self.num_layers, self.pool_size, self.length, embed_dim)  # TODO fix self.num_layers = 1
                if prompt_init == 'zero':
                    self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
                elif prompt_init == 'uniform':
                    self.prompt = nn.Parameter(torch.randn(prompt_pool_shape))
                    nn.init.uniform_(self.prompt, -1, 1)

        # if using learnable prompt keys
        if prompt_key:
            key_shape = (pool_size, embed_dim)
            if prompt_key_init == 'zero':
                self.prompt_key = nn.Parameter(torch.zeros(key_shape))
            elif prompt_key_init == 'uniform':
                self.prompt_key = nn.Parameter(torch.randn(key_shape))
                nn.init.uniform_(self.prompt_key, -1, 1)
        else:
            # else use mean of prompt as key
            # only compatible with prompt, not prefix
            prompt_mean = torch.mean(self.prompt, dim=[0, 2])
            self.prompt_key = prompt_mean

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, prompt_mask=None, prompt_idx=None, prompt_weight=None, prompt_momentum=0):
        #assert prompt_mask is not None or prompt_idx is not None or prompt_weight is not None
        assert self.prompt_pool, "In HiDe-Prompt, 'prompt_pool' must be set to True"
        out = dict()
        if self.prompt_pool:
            idx = prompt_idx

            if self.batchwise_prompt and prompt_idx is not None:
                prompt_id, id_counts = torch.unique(prompt_idx, return_counts=True, sorted=True)

                if prompt_id.shape[0] < self.pool_size:
                    prompt_id = torch.cat([prompt_id, torch.full((self.pool_size - prompt_id.shape[0],),
                                                                 torch.min(prompt_idx.flatten()),
                                                                 device=prompt_id.device)])
                    id_counts = torch.cat(
                        [id_counts, torch.full((self.pool_size - id_counts.shape[0],), 0, device=id_counts.device)])
                _, major_idx = torch.topk(id_counts, k=self.top_k)  # top_k
                major_prompt_id = prompt_id[major_idx]  # top_k
                # expand to batch
                idx = major_prompt_id.expand(x_embed.shape[0], -1).contiguous()  # B, top_k

            if prompt_mask is not None:
                idx = prompt_mask  # B, top_k
            if idx is not None:
                out['prompt_idx'] = idx
            if self.use_prefix_tune_for_e_prompt:
                if prompt_weight is not None:
                    batched_prompt_raw = torch.einsum("bp,ndplhe->ndblhe", prompt_weight,
                                                      self.prompt)  # num_layers, 2, B, top_k, length, C
                    batched_prompt_raw = batched_prompt_raw.unsqueeze(3)
                    num_layers, dual, batch_size, top_k, length, num_heads, heads_embed_dim = batched_prompt_raw.shape
                    # print(top_k)
                    batched_prompt = batched_prompt_raw.reshape(
                        num_layers, batch_size, dual, top_k * length, num_heads, heads_embed_dim
                    )
                elif prompt_momentum > 0 and prompt_mask is not None:
                    with torch.no_grad():
                        batched_prompt_momentum = self.prompt[:, :, 0:idx[0][0]].detach().clone().mean(2,
                                                                                                       keepdim=True).unsqueeze(
                            2).repeat(1, 1, idx.shape[0], 1, 1, 1, 1)
                    batched_prompt_raw = (1 - prompt_momentum) * self.prompt[:, :,
                                                                 idx] + prompt_momentum * batched_prompt_momentum
                    num_layers, dual, batch_size, top_k, length, num_heads, heads_embed_dim = batched_prompt_raw.shape
                    batched_prompt = batched_prompt_raw.reshape(
                        num_layers, batch_size, dual, top_k * length, num_heads, heads_embed_dim
                    )

                else:
                    batched_prompt_raw = self.prompt[:, :, idx]  # num_layers, B, top_k, length, C
                    num_layers, dual, batch_size, top_k, length, num_heads, heads_embed_dim = batched_prompt_raw.shape
                    batched_prompt = batched_prompt_raw.reshape(
                        num_layers, batch_size, dual, top_k * length, num_heads, heads_embed_dim
                    )
            else:
                if prompt_weight is not None:
                    batched_prompt_raw = torch.einsum("bp,npld->nbpld", prompt_weight, self.prompt)
                    num_layers, batch_size, top_k, length, embed_dim = batched_prompt_raw.shape
                    batched_prompt = batched_prompt_raw.reshape(
                        num_layers, batch_size, top_k * length, embed_dim
                    )
                else:
                    batched_prompt_raw = self.prompt[:, idx]
                    num_layers, batch_size, top_k, length, embed_dim = batched_prompt_raw.shape
                    batched_prompt = batched_prompt_raw.reshape(
                        num_layers, batch_size, top_k * length, embed_dim
                    )

        out['batched_prompt'] = batched_prompt

        return out


def ortho_penalty(t):
    return ((t @ t.T - torch.eye(t.shape[0]).to(t.device)) ** 2).mean()


def tensor_prompt(a, b, c=None, ortho=False):
    if c is None:
        p = torch.nn.Parameter(torch.FloatTensor(a,b), requires_grad=True)
    else:
        p = torch.nn.Parameter(torch.FloatTensor(a,b,c), requires_grad=True)
    if ortho:
        nn.init.orthogonal_(p)
    else:
        nn.init.uniform_(p)
    return p
