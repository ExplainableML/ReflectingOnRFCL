# -*- coding: utf-8 -*-

from typing import List
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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