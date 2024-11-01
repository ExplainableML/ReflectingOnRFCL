# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from typing import List
import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
from absl import logging
import matplotlib.pyplot as plt
import seaborn as sns
from torch.autograd import Variable
import torch.nn.functional as F
import plotly.express as px
from ..model.head.kmeans import KMeansHead


def freeze(module: nn.Module, *submodules: List[str]):
    if submodules:
        module = nn.ModuleList(
            [m for n, m in module.named_modules() if n in submodules]
        )
    for param in module.parameters():
        param.requires_grad_(False)
        param.grad = None


def unfreeze(module: nn.Module, *submodules: List[str]):
    if submodules:
        module = nn.ModuleList(
            [m for n, m in module.named_modules() if n in submodules]
        )
    for param in module.parameters():
        param.requires_grad_(True)


def get_knn_acc(cls_feature, labels, k=200, split=0.25):
    coarse = torch.tensor([get_cifar100_mapping()[l.item()] for l in labels])

    fine_acc, coarse_acc = [], []
    train_size = int(cls_feature.shape[0] * (1 - split))
    for _ in range(5):
        # split features into train and test randomly
        train_idx = np.random.choice(cls_feature.shape[0], train_size, replace=False)
        test_idx = np.setdiff1d(np.arange(cls_feature.shape[0]), train_idx)

        train_feature, train_label, train_coarse = cls_feature[train_idx], labels[train_idx], coarse[train_idx]
        test_feature, test_label, test_coarse = cls_feature[test_idx], labels[test_idx], coarse[test_idx]

        kmeans_fine = KMeansHead(100, cls_feature.shape[-1], k, train_size, torch.nn.Identity())
        kmeans_coarse = KMeansHead(20, cls_feature.shape[-1], k, train_size, torch.nn.Identity())

        train_batch_fine = [torch.zeros_like(train_feature), train_label]
        train_batch_coarse = [torch.zeros_like(train_feature), train_coarse]
        kmeans_fine(train_feature, train_batch_fine)
        kmeans_coarse(train_feature, train_batch_coarse)

        test_batch_fine = torch.zeros_like(test_feature)
        test_batch_coarse = torch.zeros_like(test_feature)
        fine_logits = kmeans_fine(test_feature, test_batch_fine)
        coarse_logits = kmeans_coarse(test_feature, test_batch_coarse)

        fine_acc.append((fine_logits.argmax(dim=1) == test_label).float().mean().item())
        coarse_acc.append((coarse_logits.argmax(dim=1) == test_coarse).float().mean().item())

    return np.mean(fine_acc), np.mean(coarse_acc)

def get_cifar100_mapping():
    return {0: 4, 1: 1, 2: 14, 3: 8, 4: 0, 5: 6, 6: 7, 7: 7, 8: 18, 9: 3, 10: 3, 11: 14, 12: 9, 13: 18, 14: 7, 15: 11,
            16: 3, 17: 9, 18: 7, 19: 11, 20: 6, 21: 11, 22: 5, 23: 10, 24: 7, 25: 6, 26: 13, 27: 15, 28: 3, 29: 15,
            30: 0, 31: 11, 32: 1, 33: 10, 34: 12, 35: 14, 36: 16, 37: 9, 38: 11, 39: 5, 40: 5, 41: 19, 42: 8, 43: 8,
            44: 15, 45: 13, 46: 14, 47: 17, 48: 18, 49: 10, 50: 16, 51: 4, 52: 17, 53: 4, 54: 2, 55: 0, 56: 17, 57: 4,
            58: 18, 59: 17, 60: 10, 61: 3, 62: 2, 63: 12, 64: 12, 65: 16, 66: 12, 67: 1, 68: 9, 69: 19, 70: 2, 71: 10,
            72: 0, 73: 1, 74: 16, 75: 12, 76: 9, 77: 13, 78: 15, 79: 13, 80: 16, 81: 19, 82: 2, 83: 4, 84: 6, 85: 19,
            86: 5, 87: 5, 88: 8, 89: 19, 90: 18, 91: 1, 92: 2, 93: 15, 94: 6, 95: 0, 96: 17, 97: 8, 98: 14, 99: 13}

class BarlowTwins(nn.Module):
    # from https://github.com/facebookresearch/barlowtwins/blob/main/main.py
    def __init__(self, lambd=5e-3, batch_size=256):
        super().__init__()
        self.lambd = lambd
        self.batch_size = batch_size

    def forward(self, z1, z2):
        # empirical cross-correlation matrix
        c = z1.T @ z2

        # sum the cross-correlation matrix between all gpus
        c.div_(self.batch_size)
        #torch.distributed.all_reduce(c)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()
        loss = on_diag + self.lambd * off_diag
        return loss


def off_diagonal(x):
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def calculate_lls_stats(distances, targets, k_values=[1, 5, 10]):
    B, L, num_classes = distances.shape

    # Reshape distances to (B * L, num_classes) and targets to (B * L, 1)
    distances_flat = distances.view(B * L, num_classes)
    targets_flat = targets.repeat_interleave(L).view(B * L, 1)

    lls_stats = {}

    for k in k_values:
        # Get the top-k predictions and indices
        _, topk_indices = distances_flat.topk(k, dim=1, largest=True)

        # Check if the true targets are within the top-k predictions
        correct_predictions = topk_indices.eq(targets_flat)

        # Calculate top-k accuracy for each sample and patch
        topk_accuracy = correct_predictions.float().sum(dim=1)# / k
        topk_accuracy = topk_accuracy.sum() / (B * L)

        lls_stats[f'Sim Top{k} Accuracy'] = topk_accuracy.item() * 100

    # compute average class similarities
    class_similarities = torch.zeros(num_classes, num_classes)
    for i in range(num_classes):
        class_similarities[i, :] = distances_flat[targets_flat.squeeze(-1) == i, :].mean(dim=0)
    # create heatmap
    fig = px.imshow(class_similarities.cpu().numpy(), zmin=0, zmax=1, color_continuous_scale='RdBu')
    #fig, ax = plt.subplots(figsize=(12, 10))
    #sns.heatmap(class_similarities, annot=True, fmt='.2f', ax=ax, cmap='RdBu')
    #ax.set_title('Average Class Similarities', fontsize=16)
    lls_stats['Class Similarities'] = fig
    #fig.savefig('class_similarities.png')
    return lls_stats


def variable(t: torch.Tensor, use_cuda=True, **kwargs):
    if torch.cuda.is_available() and use_cuda:
        t = t.cuda()
    return Variable(t, **kwargs)


class EWC(object):
    def __init__(self, model: nn.Module, dataset: list):

        self.model = model
        self.dataset = dataset

        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad and not n.startswith('head')}
        self._means = {}
        self._precision_matrices = self._diag_fisher()

        for n, p in deepcopy(self.params).items():
            self._means[n] = variable(p.data)

    def _diag_fisher(self):
        precision_matrices = {}
        for n, p in deepcopy(self.params).items():
            p.data.zero_()
            precision_matrices[n] = variable(p.data)

        self.model.eval()
        for batch in self.dataset:
            input, _, _ = batch
            self.model.zero_grad()
            input = variable(input)
            output = self.model(input)
            output = output['logits'] if isinstance(output, dict) else output
            output = output.view(1, -1)
            label = output.max(1)[1].view(-1)
            loss = F.nll_loss(F.log_softmax(output, dim=1), label)
            loss.backward()

            for n, p in self.model.named_parameters():
                if p.requires_grad and not n.startswith('head'):
                    precision_matrices[n].data += p.grad.data ** 2 / len(self.dataset)

        precision_matrices = {n: p for n, p in precision_matrices.items()}
        return precision_matrices

    def penalty(self, model: nn.Module):
        loss = 0
        for n, p in model.named_parameters():
            if p.requires_grad and not n.startswith('head'):
                _loss = self._precision_matrices[n] * (p - self._means[n]) ** 2
                loss += _loss.sum()
        return loss


class SI(object):
    def __init__(self, model: nn.Module, si_c=0, epsilon=0.1):

        self.model = model
        self.si_c = si_c  # -> hyperparam: how strong to weigh SI-loss ("regularisation strength")
        self.epsilon = epsilon  # -> dampening parameter: bounds 'omega' when squared parameter-change goes to 0
        self.omega_max = None  # -> max value for any element in 'omega' (to prevent parameters from becoming too rigid)

        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad and not n.startswith('head')}

        self.prev_task, self.omega, self.W, self.p_old = {}, {}, {}, {}
        for n, p in deepcopy(self.params).items():
            self.prev_task[n] = variable(p.data)
            self.omega[n] = 0
            self.W[n] = p.data.clone().zero_()
            self.p_old[n] = p.data.clone()

    def update_omega(self):
        '''After completing training on a task, update the per-parameter regularization strength.

        [W]         <dict> estimated parameter-specific contribution to changes in total loss of completed task
        [epsilon]   <float> dampening parameter (to bound [omega] when [p_change] goes to 0)'''

        # Loop over all parameters
        for n, p in self.params.items():
            if p.requires_grad:

                # Find/calculate new values for quadratic penalty on parameters
                p_prev = self.prev_task[n]
                p_current = p.detach().clone()
                p_change = p_current - p_prev
                omega_add = self.W[n]/(p_change**2 + self.epsilon)
                try:
                    omega = self.omega[n]
                except AttributeError:
                    omega = p.detach().clone().zero_()
                omega_new = omega + omega_add

                # If requested, clamp the value of omega
                if self.omega_max is not None:
                    omega_new = torch.clamp(omega_new, min=0, max=self.omega_max)

                # Store these new values in the model
                self.prev_task[n] = p_current
                self.omega[n] = omega_new

    def update_w(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad and not n.startswith('head'):
                if p.grad is not None:
                    self.W[n].add_(-p.grad * (p.detach() - self.p_old[n]))
                self.p_old[n] = p.detach().clone()

    def penalty(self, model: nn.Module):
        '''Calculate SI's surrogate loss.'''
        try:
            losses = []
            for n, p in model.named_parameters():
                if p.requires_grad and not n.startswith('head'):
                    prev_values = self.prev_task[n]
                    omega = self.omega[n]
                    # Calculate SI's surrogate loss, sum over all parameters
                    losses.append((omega * (p-prev_values)**2).sum())
            return sum(losses) if len(losses)>0 else torch.tensor(0.)
        except AttributeError:
            # SI-loss is 0 if there is no stored omega yet
            return torch.tensor(0.)

def hide_transfer_prompt(cfg, model, optimizer, task_id):
    # Transfer previous learned prompt params to the new prompt
    if cfg.prompt_pool and cfg.shared_prompt_pool:
        if task_id > 0:
            prev_start = (task_id - 1) * cfg.top_k
            prev_end = task_id * cfg.top_k

            cur_start = prev_end
            cur_end = (task_id + 1) * cfg.top_k

            if (prev_end > cfg.pool_size) or (cur_end > cfg.pool_size):
                pass
            else:
                cur_idx = (
                    slice(None), slice(None), slice(cur_start, cur_end)) if cfg.use_prefix_tune_for_e_prompt else (
                    slice(None), slice(cur_start, cur_end))
                prev_idx = (
                    slice(None), slice(None),
                    slice(prev_start, prev_end)) if cfg.use_prefix_tune_for_e_prompt else (
                    slice(None), slice(prev_start, prev_end))

                with torch.no_grad():
                    if model.e_prompt.prompt.grad is not None:
                        model.e_prompt.prompt.grad.zero_()
                    model.e_prompt.prompt[cur_idx] = model.e_prompt.prompt[prev_idx]
                    # optimizer.param_groups[0]['params'] = model.parameters()

    # Transfer previous learned prompt param keys to the new prompt
    if cfg.prompt_pool and cfg.shared_prompt_key:
        if task_id > 0:
            prev_start = (task_id - 1) * cfg.top_k
            prev_end = task_id * cfg.top_k

            cur_start = prev_end
            cur_end = (task_id + 1) * cfg.top_k

            with torch.no_grad():
                if model.e_prompt.prompt_key.grad is not None:
                    model.e_prompt.prompt_key.grad.zero_()
                model.e_prompt.prompt_key[cur_idx] = model.e_prompt.prompt_key[prev_idx]
                optimizer.param_groups[0]['params'] = model.parameters()


def orth_loss(features, targets, device, weight, cls_mean):
    if cls_mean:
        # orth loss of this batch
        sample_mean = []
        for k, v in cls_mean.items():
            if isinstance(v, list):
                sample_mean.extend(v)
            else:
                sample_mean.append(v)
        sample_mean = torch.stack(sample_mean, dim=0).to(device, non_blocking=True)
        M = torch.cat([sample_mean, features], dim=0)
        sim = torch.matmul(M, M.t()) / 0.8
        loss = torch.nn.functional.cross_entropy(sim, torch.range(0, sim.shape[0] - 1).long().to(device))
        # print(loss)
        return weight * loss
    else:
        sim = torch.matmul(features, features.t()) / 0.8
        loss = torch.nn.functional.cross_entropy(sim, torch.range(0, sim.shape[0] - 1).long().to(device))
        return weight * loss
        # return 0.


@torch.no_grad()
def _compute_mean(mode, model, query_function, data_loader, cls_mean, cls_cov, device: torch.device, task_id,
                  args=None, debug=False):
    model.eval()
    all_features = []
    all_targets = []
    for i, (inputs, targets, task_ids) in enumerate(data_loader):
        inputs = inputs.to(device, non_blocking=True)
        if mode == 'HIDE':
            prompt_id = torch.full((inputs.shape[0], 1), task_id)
            features = model((inputs, task_id, prompt_id, None, True, False, 0))['pre_logits']
        elif mode == 'HIDE-Q' or mode == 'OA':
            features = model(inputs)['pre_logits']
        elif mode == 'L2P':
            if query_function is not None:
                if query_function == 'model':
                    output = model((inputs, 'query'))
                else:
                    output = query_function(inputs)
                cls_features = output['pre_logits']
            else:
                cls_features = None
            features = model((inputs, cls_features, None))['pre_logits']
        else:
            raise NotImplementedError
        all_features.append(features.cpu())
        all_targets.append(targets.cpu())
    all_features = torch.cat(all_features, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    unique_targets = all_targets.unique()

    for cls_id in unique_targets:
        features_per_cls = all_features[all_targets == cls_id]

        if args.ca_storage_efficient_method == 'covariance':
            # print(features_per_cls.shape)
            cls_mean[cls_id] = features_per_cls.mean(dim=0)
            cls_cov[cls_id] = torch.cov(features_per_cls.T) + (torch.eye(cls_mean[cls_id].shape[-1]) * 1e-4).to(device)

        if args.ca_storage_efficient_method == 'variance':
            # print(features_per_cls.shape)
            cls_mean[cls_id] = features_per_cls.mean(dim=0)
            cls_cov[cls_id] = torch.diag(
                torch.cov(features_per_cls.T) + (torch.eye(cls_mean[cls_id].shape[-1]) * 1e-4).to(device))
        if args.ca_storage_efficient_method == 'multi-centroid':
            from sklearn.cluster import KMeans
            n_clusters = args.n_centroids
            features_per_cls = features_per_cls.cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters)
            kmeans.fit(features_per_cls)
            cluster_lables = kmeans.labels_
            cluster_means = []
            cluster_vars = []
            for i in range(n_clusters):
                cluster_data = features_per_cls[cluster_lables == i]
                cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(device)
                cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(device)
                cluster_means.append(cluster_mean)
                cluster_vars.append(cluster_var)

            cls_mean[cls_id] = cluster_means
            cls_cov[cls_id] = cluster_vars


def optimise_ridge_parameter(Features, Y):
    ridges = 10.0 ** np.arange(-8, 9)
    num_val_samples = int(Features.shape[0] * 0.8)
    losses = []
    Q_val = Features[0:num_val_samples, :].T @ Y[0:num_val_samples, :]
    G_val = Features[0:num_val_samples, :].T @ Features[0:num_val_samples, :]
    for ridge in ridges:
        Wo = torch.linalg.solve(G_val + ridge * torch.eye(G_val.size(dim=0)),
                                Q_val).T  # better nmerical stability than .inv
        Y_train_pred = Features[num_val_samples::, :] @ Wo.T
        losses.append(F.mse_loss(Y_train_pred, Y[num_val_samples::, :]))
    ridge = ridges[np.argmin(np.array(losses))]
    logging.info("Optimal lambda: " + str(ridge))
    return ridge


def target2onehot(targets, n_classes):
    onehot = torch.zeros(targets.shape[0], n_classes).to(targets.device)
    onehot.scatter_(dim=1, index=targets.long().view(-1, 1), value=1.0)
    return onehot
