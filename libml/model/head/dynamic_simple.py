# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""


import torch
import torch.nn as nn

from .simple import SimpleHead


class DynamicSimpleHead(SimpleHead):
    def __init__(
        self,
        num_classes: int = 0,
        num_features: int = 2048,
        bias: bool = True,
        pool: nn.Module = nn.AdaptiveAvgPool2d(1),
        neck: nn.Module = nn.Identity(),
        two_layer: bool = False,
        softmax: bool = False,
        use_rp: bool = False,
        M: int = 0,
    ):
        super().__init__(num_classes, num_features, bias, pool, neck, two_layer)
        if softmax:
            self.softmax = nn.Softmax(dim=1)
        else:
            self.softmax = nn.Identity()
        self.M = M
        if M > 0:
            self.W_rand = nn.Parameter(torch.randn(num_features, M), requires_grad=False)
        else:
            self.W_rand = None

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

        self.classifiers = nn.ModuleList()

        if self.num_classes > 0:
            self.append(self.num_classes)

    def append(self, num_classes: int):
        if self.M > 0:
            args = [self.M, num_classes]
        else:
            args = [self.num_features, num_classes]
        classifier = self._create_classifier(*args, bias=self.bias)

        self.classifiers.append(classifier)
        if len(self.classifiers) > 1 or self.num_classes == 0:
            self.num_classes += num_classes

    def classify(self, input: torch.Tensor):
        if self.W_rand is not None:
            input = torch.nn.functional.relu(input @ self.W_rand)
        output = [self.softmax(classifier(input)) for classifier in self.classifiers]
        output = torch.cat(output, dim=1)
        return output

    def forward(self, input, batch: tuple):
        if len(input.shape) == 3:
            output = self.pool(input).flatten(1)
            output = self.neck(output)
        else:
            output = input

        if self.feature_mode:
            return output

        output = self.classify(output)

        return output


class DynamicSimpleHeadBiC(DynamicSimpleHead):
    def __init__(
        self,
        num_classes: int = 0,
        num_features: int = 2048,
        bias: bool = True,
        pool: nn.Module = nn.AdaptiveAvgPool2d(1),
        neck: nn.Module = nn.Identity(),
        two_layer: bool = False,
        softmax: bool = False,
    ):
        super().__init__(num_classes, num_features, bias, pool, neck, two_layer)

    def setup(
            self,
            pool: nn.Module = nn.AdaptiveAvgPool2d(1),
            neck: nn.Module = nn.Identity(),
    ):
        self.pool, self.neck = pool, neck

        self.classifiers = nn.ModuleList()
        self.bias_alphas = nn.ParameterList()
        self.bias_betas = nn.ParameterList()

        if self.num_classes > 0:
            self.append(self.num_classes)

    def append(self, num_classes: int):
        args = [self.num_features, num_classes]
        classifier = self._create_classifier(*args, bias=self.bias)
        alpha = nn.Parameter(torch.ones(1, requires_grad=True))
        beta = nn.Parameter(torch.zeros(1, requires_grad=True))

        self.classifiers.append(classifier)
        self.bias_alphas.append(alpha)
        self.bias_betas.append(beta)
        if len(self.classifiers) > 1 or self.num_classes == 0:
            self.num_classes += num_classes

    def freeze_bias_layers(self):
        for alpha, beta in zip(self.bias_alphas, self.bias_betas):
            alpha.requires_grad = False
            beta.requires_grad = False

    def unfreeze_bias_layers(self):
        self.bias_alphas[-1].requires_grad = True
        self.bias_betas[-1].requires_grad = True

    def classify(self, input: torch.Tensor):
        output = [alpha * classifier(input) + beta for classifier, alpha, beta in zip(self.classifiers, self.bias_alphas, self.bias_betas)]
        output = torch.cat(output, dim=1)
        return output

    def print_bias_layers(self):
        print("Bias Alphas and Betas")
        for alpha, beta in zip(self.bias_alphas, self.bias_betas):
            print(alpha, beta)
