# -*- coding: utf-8 -*-

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import mahalanobis

from ..misc.scaler import Scaler


class Prompt(nn.Module):
    def __init__(
        self,
        length: int = 5,
        dim: int = 512,
        position: int = 1,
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
    def __init__(self, length=5, embed_dim=768, prompt_init='uniform'):
        super().__init__()

        self.length = length
        self.embed_dim = embed_dim
        self.prompt_init = prompt_init

        prompt_shape = (length, embed_dim)
        if prompt_init == 'zero':
            self.prompt = nn.Parameter(torch.zeros(prompt_shape))
        elif prompt_init == 'uniform':
            self.prompt = nn.Parameter(torch.randn(prompt_shape))
            nn.init.uniform_(self.prompt, -1, 1)

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, prompt_mask=None, cls_features=None):
        out = dict()

        batched_prompt = self.prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1)

        # The input with the prompt concatenated to the front. [B, prompt+token, C]
        out['total_prompt_len'] = batched_prompt.shape[1]
        out['prompted_embedding'] = torch.cat([batched_prompt, x_embed], dim=1)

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
            else:
                raise NotImplementedError("Not supported way of calculating embedding keys!")

            prompt_key_norm = self.l2_normalize(self.prompt_key, dim=-1)  # Pool_size, C
            x_embed_norm = self.l2_normalize(x_embed_mean, dim=-1)  # B, C

            similarity = torch.matmul(prompt_key_norm, x_embed_norm.t())  # pool_size, B or Pool_size, #class, B
            similarity = similarity.t()  # B, pool_size

            (similarity_top_k, idx) = torch.topk(similarity, k=self.top_k, dim=1)  # B, top_k
            out['similarity'] = similarity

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
    def __init__(self, embed_dim=768, num_patches=196, proj_dim=64, prompt_init='zero', num_increment_classes=10,
                 projection='linear', temperature=1e3, use_stats=True, freeze_old=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.proj_dim = proj_dim
        self.prompt_init = prompt_init
        self.temperature = temperature
        self.use_stats = use_stats
        self.freeze_old = freeze_old
        self.current_labels = None
        self.num_increment_classes = num_increment_classes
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

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def init_stats(self):
        if self.stats_mean is None and self.stats_cov is None and self.class_counts is None and self.class_patch_embeddings is None:
            self.stats_mean = torch.zeros(self.num_increment_classes, self.num_patches, self.proj_dim)
            self.stats_cov = torch.zeros(self.num_increment_classes, self.num_patches, self.proj_dim, self.proj_dim)
            self.stats_inv_cov = torch.zeros(self.num_increment_classes, self.num_patches, self.proj_dim, self.proj_dim)
            self.class_counts = torch.zeros(self.num_increment_classes, self.num_patches)
            self.class_patch_embeddings = {c: None for c in range(self.num_increment_classes)}
        else:
            self.stats_mean = torch.cat([self.stats_mean, torch.zeros(self.num_increment_classes, self.num_patches, self.proj_dim, device=self.stats_mean.device)])
            self.stats_cov = torch.cat([self.stats_cov, torch.zeros(self.num_increment_classes, self.num_patches, self.proj_dim, self.proj_dim, device=self.stats_cov.device)])
            self.stats_inv_cov = torch.cat([self.stats_inv_cov,
                                        torch.zeros(self.num_increment_classes, self.num_patches, self.proj_dim,
                                                    self.proj_dim, device=self.stats_cov.device)])
            self.class_counts = torch.cat([self.class_counts, torch.zeros(self.num_increment_classes, self.num_patches, device=self.class_counts.device)])
            for c in range(self.num_increment_classes):
                self.class_patch_embeddings = {c: None for c in range(self.last_class, self.num_increment_classes + self.last_class)}

    def init_prompt_pool(self):
        if self.prompt_init == 'zero':
            new_prompt_pool = nn.Parameter(torch.zeros(self.num_increment_classes, self.embed_dim))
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

    def update_stats_online(self, x_embed, targets):
        x_embed = self.projectors(x_embed)
        B, L, C = x_embed.shape

        classes = torch.unique(targets)
        for c in classes:
            for p in range(self.num_patches):
                patch_embeddings = x_embed[targets == c, p]  # N, C
                N = patch_embeddings.shape[0]

                new_mean = torch.mean(patch_embeddings, dim=0)  # C
                self.stats_mean[c][p] += torch.sum(patch_embeddings, dim=0)

                delta = patch_embeddings - new_mean  # N, C
                new_cov = torch.sum(torch.bmm(delta.unsqueeze(2), delta.unsqueeze(1)), dim=0) # C, C
                self.stats_cov[c][p] += new_cov

                self.class_counts[c][p] += N

        self.stats_mean = self.stats_mean.to(x_embed.device)
        self.stats_cov = self.stats_cov.to(x_embed.device)

    def update_stats(self, x_embed, targets):
        if not self.use_stats:
            return
        x_embed = self.projectors(x_embed)

        classes = torch.unique(targets)
        for c in classes:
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
            self.stats_mean[c] = mean
            self.stats_cov[c] = cov.view(N, L, C, C).mean(dim=0)
            self.stats_inv_cov[c] = inv_cov.view(N, L, C, C).mean(dim=0)
        self.last_class += self.num_increment_classes

    def forward(self, x_embed, patch_features):
        out = dict()
        patch_features = self.projectors(patch_features)  # B, L, C
        B, L, C = x_embed.shape
        n_classes = self.stats_mean.shape[0]
        dist = torch.zeros(B, L, n_classes, device=x_embed.device)
        if self.use_stats:
            for c in range(n_classes):
                dist[:, :, c] = batch_mahalanobis(patch_features, self.stats_mean[c].to(x_embed.device), self.stats_inv_cov[c].to(x_embed.device))
            dist = dist / self.temperature
            sim = torch.exp(-dist)
        else:
            sim = torch.ones_like(dist)
        sim = sim / torch.sum(sim, dim=2).unsqueeze(2)

        out['sim'] = sim

        # Reshape parameters to (1, 1, num_classes, C)
        prompts = torch.cat([param for param in self.prompt_pool], dim=0).unsqueeze(0).unsqueeze(0)
        # Element-wise multiplication of distances with parameters
        weighted_prompts = sim.unsqueeze(-1) * prompts
        # Sum along the num_classes dimension to get the weighted combination
        prompt = torch.sum(weighted_prompts, dim=-2)
        out['prompt'] = prompt

        prompted_x_embed = x_embed + prompt
        if torch.isnan(prompted_x_embed).any():
            raise ValueError('NaN detected in prompted_x_embed')
        out['prompted_embedding'] = prompted_x_embed

        return out

    def reduce(self, x: torch.Tensor):
        return x


def batch_mahalanobis(x_embed, stats_mean, stats_inv_cov, epsilon=1e-5):
    B, L, C = x_embed.shape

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