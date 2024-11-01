# -*- coding: utf-8 -*-
"""
This script is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

import math
import torch
import copy
from torch import nn
from torch.nn import functional as F


from .simple import SimpleHead
from ..avg_token import AvgToken

from ..utils import target2onehot, optimise_ridge_parameter


class CosineLinear(nn.Module):
    def __init__(self, in_features, out_features, nb_proxy=1, to_reduce=False, sigma=True):
        super(CosineLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features * nb_proxy
        self.nb_proxy = nb_proxy
        self.to_reduce = to_reduce
        self.weight = nn.Parameter(torch.Tensor(self.out_features, in_features))
        self.bias = None
        if sigma:
            self.sigma = nn.Parameter(torch.Tensor(1))
        else:
            self.register_parameter('sigma', None)
        self.reset_parameters()
        self.use_RP = False

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.sigma is not None:
            self.sigma.data.fill_(1)

    def forward(self, input):
        if not self.use_RP:
            out = F.linear(F.normalize(input, p=2, dim=1), F.normalize(self.weight, p=2, dim=1))
        else:
            if self.W_rand is not None:
                inn = torch.nn.functional.relu(input @ self.W_rand)
            else:
                inn=input
                #inn=torch.bmm(input[:,0:100].unsqueeze(-1), input[:,0:100].unsqueeze(-2)).flatten(start_dim=1) #interaction terms instead of RP
            out = F.linear(inn,self.weight)

        if self.to_reduce:
            # Reduce_proxy
            out = reduce_proxies(out, self.nb_proxy)

        if self.sigma is not None:
            out = self.sigma * out

        return out


class DynamicNMCHead(SimpleHead):
    def __init__(
        self,
        num_classes: int = 0,
        num_features: int = 2048,
        bias: bool = False,
        pool: nn.Module = AvgToken(0, 1),
        neck: nn.Module = nn.Identity(),
        use_rp: bool = False,
        M: int = 0,
    ):
        super().__init__(num_classes, num_features, bias, pool, neck)
        self.num_increment_classes = num_classes

        self.class_counts = torch.zeros(num_classes, dtype=torch.long)

        self.use_rp = use_rp
        self.M = M
        self.W_rand = None
        self.Q = None
        self.G = None

    @property
    def embeddings(self):
        weights = [classifier.weight for classifier in self.classifiers]
        return torch.cat(weights)

    def setup(
        self,
        pool: nn.Module = nn.AdaptiveAvgPool2d(1),
        neck: nn.Module = nn.Identity(),
    ):
        self.pool, self.neck = pool, neck

        self.classifier = None

        if self.num_classes > 0:
            self.append(self.num_classes)

    def append(self, num_classes: int):
        self.num_classes += num_classes
        args = [self.M, self.num_classes]
        classifier = self._create_classifier(*args, bias=self.bias)
        classifier.W_rand = self.W_rand
        classifier.use_RP = self.use_rp

        if self.classifier is not None:
            nb_output = self.classifier.out_features
            weight = copy.deepcopy(self.classifier.weight.data)
            classifier.sigma.data = self.classifier.sigma.data
            weight = torch.cat([weight, torch.zeros(self.num_classes - nb_output, self.M).to(self.classifier.weight.device)])
            classifier.weight = nn.Parameter(weight, requires_grad=False)
        self.classifier = classifier

    def setup_RP(self, total_num_classes, device):
        self.initiated_G = False
        self.classifier.use_RP = True
        if self.M > 0:
            # RP with M > 0
            self.classifier.weight = nn.Parameter(
                torch.Tensor(self.classifier.out_features, self.M).to(device=device))  # num classes in task x M
            self.classifier.reset_parameters()
            self.classifier.W_rand = torch.randn(self.num_features, self.M).to(device=device)
            self.W_rand = copy.deepcopy(
                self.classifier.W_rand)  # make a copy that gets passed each time the head is replaced
        else:
            # no RP, only decorrelation
            self.M = self.classifier.in_features  # this M is L in the paper
        self.Q = torch.zeros(self.M, total_num_classes)
        self.G = torch.zeros(self.M, self.M)

    def update_RP(self, features, labels, total_num_classes, device):
        Y = target2onehot(labels, total_num_classes)
        # print('Number of pre-trained feature dimensions = ',Features_f.shape[-1])
        if self.M > 0:
            Features_h = torch.nn.functional.relu(features @ self.classifier.W_rand.cpu())
        else:
            Features_h = features
        self.Q = self.Q + Features_h.T @ Y
        self.G = self.G + Features_h.T @ Features_h
        ridge = optimise_ridge_parameter(Features_h, Y)
        Wo = torch.linalg.solve(self.G + ridge * torch.eye(self.G.size(dim=0)),
                                self.Q).T  # better numerical stability than .inv
        self.classifier.weight.data = Wo[0:self.classifier.weight.shape[0], :].to(device=device)

    def update_nmc(self, features, labels):
        unique_labels = torch.unique(labels)
        for label in unique_labels:
            count = torch.sum(labels == label)
            mask = labels == label
            classifier_id = label // self.num_increment_classes

            weights = self.classifiers[classifier_id].weight
            weights_scaled = weights[label % self.num_increment_classes] * self.class_counts[label]
            weights_scaled += torch.sum(features[mask], dim=0)
            self.class_counts[label] += count.to(self.class_counts.device)
            weights_update = weights.clone()
            weights_update[label % self.num_increment_classes] = weights_scaled / self.class_counts[label]
            # check for nan in weights_update
            if torch.isnan(weights_update).any():
                raise ValueError("NaN in weights_update")
            self.classifiers[classifier_id].weight.data = weights_update

    def _create_classifier(
        self,
        num_features: int,
        num_classes: int,
        bias=True,
    ):
        assert num_features > 0 and num_classes > 0

        classifier = CosineLinear(num_features, num_classes)
        self.weights_init(classifier)

        return classifier

    def classify(self, input: torch.Tensor):
        output = [classifier(input) for classifier in self.classifiers]
        output = torch.cat(output, dim=1)
        return output

    def reset_current_parameters(self):
        self.weights_init(self.classifier)
        self.class_counts[-self.num_increment_classes:] = 0

    def forward(self, features: torch.Tensor, batch: tuple):
        labels = batch[-1] if isinstance(batch, (list, tuple)) else None
        output = self.pool(features).flatten(1)
        output = self.neck(output)
        if self.feature_mode:
            return output

        if labels is not None and not self.use_rp:
            self.setup_nmc(output, labels)

        #output = self.classify(output)
        output = self.classifier(output)
        return output


def reduce_proxies(out, nb_proxy):
    if nb_proxy == 1:
        return out
    bs = out.shape[0]
    nb_classes = out.shape[1] / nb_proxy
    assert nb_classes.is_integer(), 'Shape error'
    nb_classes = int(nb_classes)

    simi_per_class = out.view(bs, nb_classes, nb_proxy)
    attentions = F.softmax(simi_per_class, dim=-1)

    return (attentions * simi_per_class).sum(-1)