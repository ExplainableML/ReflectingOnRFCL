# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from collections import defaultdict
from copy import deepcopy
from typing import List, Tuple

import numpy as np
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from absl import logging
from continuum.scenarios.base import _BaseScenario as Scenario
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import TensorDataset


class Memory:
    def __init__(
        self,
        max_size: int,
        num_samples_per_class: int,
        norm_feature: bool,
    ):
        super().__init__()
        self.max_size = max_size
        self.num_samples_per_class = num_samples_per_class
        self.norm_feature = norm_feature
        self.container = []

    def __getitem__(self, idx):
        return self.container[idx]

    def select(
        self, features: torch.Tensor, num_samples: int
    ) -> List[List[int]]:
        raise NotImplementedError

    def delete(
        self,
        indices: List[int],
        num_samples: int,
    ) -> Tuple[List[int], List[int]]:
        return indices[:num_samples], indices[num_samples:]

    def update(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        dry_run: bool = False,
    ) -> List[List[int]]:
        cls_features, cls_indices = defaultdict(list), defaultdict(list)
        offset, device = 0, next(model.parameters()).device
        for _, batch in enumerate(dataloader):
            if hasattr(model.backbone, "prompt"):
                model.backbone.prompt.current_labels = batch[1]
            feature, target = model(batch[0].to(device)), batch[1]
            if isinstance(feature, dict):
                feature = feature["logits"]
            indices = torch.arange(target.shape[0]) + offset
            for t in target.unique().tolist():
                selected = target == t
                cls_features[t].append(feature[selected])
                cls_indices[t].append(indices[selected])
            offset += target.shape[0]

        cls_features = {k: torch.cat(v) for k, v in cls_features.items()}
        cls_indices = {k: torch.cat(v) for k, v in cls_indices.items()}

        n_old, n_new = min(cls_features.keys()), len(cls_features)
        container = self.container[:n_old]
        num_samples_per_class = self.num_samples_per_class
        if num_samples_per_class < 1:  # dynamic adjust
            num_samples_per_class = self.max_size // (n_new + n_old)
            container = [
                self.delete(item, num_samples_per_class)[0]
                for item in container
            ]
        container = container + [[] for _ in range(n_new)]
        for t in sorted(cls_features.keys()):
            features = cls_features[t]
            if self.norm_feature:
                features = F.normalize(features, dim=1)
            selected = self.select(features, num_samples_per_class)
            container[t] = cls_indices[t][selected].tolist()

        if not dry_run:
            self.container = container

        return container

    def to_dataset(self, scenario: Scenario, current_task: int):
        dataset = deepcopy(scenario[0])
        dataset._x = dataset._x[:0]
        dataset._y = dataset._y[:0]
        dataset._t = dataset._t[:0]
        container = self.container[:]
        for t, n_classes in enumerate(scenario.increments[:current_task]):
            indices = sum(container[:n_classes], [])
            container = container[n_classes:]
            dataset.add_samples(*scenario[t].get_raw_samples(indices))
            logging.info(f"Added {len(indices)} samples for task {t}")
        targets = dataset._y
        class_counts = np.bincount(targets)
        logging.info(f"Class counts: {class_counts}")
        logging.info(f"Total number of samples: {sum(class_counts)}")
        return dataset


class SampleMemory:
    """
    The memory buffer of rehearsal method.
    """

    def __init__(self, max_size, n_tasks=None, mode='reservoir', norm_feature=False, num_samples_per_class=50):
        assert mode in ('ring', 'reservoir')
        self.buffer_size = max_size
        self.num_seen_examples = 0
        self.functional_index = eval(mode)
        if mode == 'ring':
            assert n_tasks is not None
            self.task_number = n_tasks
            self.buffer_portion_size = max_size // n_tasks
        self.attributes = ['examples', 'labels', 'logits', 'task_labels']

    def to(self, device):
        for attr_str in self.attributes:
            if hasattr(self, attr_str):
                setattr(self, attr_str, getattr(self, attr_str).to(device))
        return self

    def __len__(self):
        return min(self.num_seen_examples, self.buffer_size)

    def init_tensors(self, examples: torch.Tensor, labels: torch.Tensor,
                     logits: torch.Tensor, task_labels: torch.Tensor) -> None:
        """
        Initializes just the required tensors.
        :param examples: tensor containing the images
        :param labels: tensor containing the labels
        :param logits: tensor containing the outputs of the network
        :param task_labels: tensor containing the task labels
        """
        for attr_str in self.attributes:
            attr = eval(attr_str)
            if attr is not None and not hasattr(self, attr_str):
                typ = torch.int64 if attr_str.endswith('els') else torch.float32
                setattr(self, attr_str, torch.zeros((self.buffer_size,
                        *attr.shape[1:]), dtype=typ))

    def update(self, loader):
        for _, batch in enumerate(loader):
            examples, labels = batch[:2]
            self.update_batch(examples, labels)

    def update_batch(self, examples: torch.Tensor, labels: torch.Tensor = None, logits: torch.Tensor = None, task_labels: torch.Tensor = None) -> None:
        """
        Adds the data to the memory buffer according to the reservoir strategy.
        :param examples: tensor containing the images
        :param labels: tensor containing the labels
        :param logits: tensor containing the outputs of the network
        :param task_labels: tensor containing the task labels
        :return:
        """
        if not hasattr(self, 'examples'):
            self.init_tensors(examples, labels, logits, task_labels)
        for i in range(examples.shape[0]):
            index = reservoir(self.num_seen_examples, self.buffer_size)
            self.num_seen_examples += 1
            if index >= 0:
                self.examples[index] = examples[i]
                if labels is not None:
                    self.labels[index] = labels[i]
                if logits is not None:
                    self.logits[index] = logits[i]
                if task_labels is not None:
                    self.task_labels[index] = task_labels[i]
        test = 1

    def get_data(self, transform: nn.Module = None, device='cpu', return_index=False) -> Tuple:
        """
        Returns the data in the memory buffer.
        :param transform: the transformation to be applied (data augmentation)
        :param device: the device to which the data should be moved
        :param return_index: whether to return the indices of the data
        :return:
        """
        if transform is None:
            def transform(x): return x
        else:
            transform = torchvision.transforms.Compose(transform)
        ret_tuple = (torch.stack([transform(ee.cpu()) for ee in self.examples]).to(device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str)
                ret_tuple += (attr.to(device),)
        if return_index:
            ret_tuple += (torch.arange(self.num_seen_examples, device=device),)
        return ret_tuple

    def get_data_batch(self, size: int, transform: nn.Module = None, device='cpu', return_index=False) -> Tuple:
        """
        Random samples a batch of size items.
        :param size: the number of requested items
        :param transform: the transformation to be applied (data augmentation)
        :param device: the device to which the data should be moved
        :param return_index: whether to return the indices of the data
        :return:
        """
        if size > min(self.num_seen_examples, self.examples.shape[0]):
            size = min(self.num_seen_examples, self.examples.shape[0])

        choice = np.random.choice(min(self.num_seen_examples, self.examples.shape[0]),
                                  size=size, replace=False)
        if transform is None:
            def transform(x): return x
        else:
            transform = torchvision.transforms.Compose(transform)
        ret_tuple = (torch.stack([transform(ee.cpu()) for ee in self.examples[choice]]).to(device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str)
                ret_tuple += (attr[choice],)

        if not return_index:
            return ret_tuple
        else:
            return (torch.tensor(choice).to(self.device), ) + ret_tuple

    def get_data_by_index(self, indexes, transform: nn.Module = None, device='cpu') -> Tuple:
        """
        Returns the data by the given index.
        :param indexes: the index of the item
        :param transform: the transformation to be applied (data augmentation)
        :param device: the device to which the data should be moved
        :return:
        """
        if transform is None:
            def transform(x): return x
        else:
            transform = torchvision.transforms.Compose(transform)
        ret_tuple = (torch.stack([transform(ee.cpu())
                                  for ee in self.examples[indexes]]).to(device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str).to(device)
                ret_tuple += (attr[indexes],)
        return ret_tuple

    def get_data_loader(self, batch_size, transform: nn.Module = None, shuffle=True, return_index=False):
        return DataLoader(
            TensorDataset(*self.get_data(transform, return_index=return_index)),
            batch_size=batch_size, shuffle=shuffle)

    def to_dataset(self, scenario: Scenario, current_task: int):
        dataset = deepcopy(scenario[0])
        dataset._x = dataset._x[:0]
        dataset._y = dataset._y[:0]
        dataset._t = dataset._t[:0]
        container = self.container[:]
        for t, n_classes in enumerate(scenario.increments[:current_task]):
            indices = sum(container[:n_classes], [])
            container = container[n_classes:]
            dataset.add_samples(*scenario[t].get_raw_samples(indices))
        return dataset

    def is_empty(self) -> bool:
        """
        Returns true if the buffer is empty, false otherwise.
        """
        if self.num_seen_examples == 0:
            return True
        else:
            return False

    def get_all_data(self, transform: nn.Module = None) -> Tuple:
        """
        Return all the items in the memory buffer.
        :param transform: the transformation to be applied (data augmentation)
        :return: a tuple with all the items in the memory buffer
        """
        if transform is None:
            def transform(x): return x
        else:
            transform = torchvision.transforms.Compose(transform)
        ret_tuple = (torch.stack([transform(ee) for ee in self.examples]),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str)
                ret_tuple += (attr,)
        return ret_tuple

    def empty(self) -> None:
        """
        Set all the tensors to None.
        """
        for attr_str in self.attributes:
            if hasattr(self, attr_str):
                delattr(self, attr_str)
        self.num_seen_examples = 0


def reservoir(num_seen_examples: int, buffer_size: int) -> int:
    """
    Reservoir sampling algorithm.
    :param num_seen_examples: the number of seen examples
    :param buffer_size: the maximum buffer size
    :return: the target index if the current image is sampled, else -1
    """
    if num_seen_examples < buffer_size:
        return num_seen_examples

    rand = np.random.randint(0, num_seen_examples + 1)
    if rand < buffer_size:
        return rand
    else:
        return -1


def ring(num_seen_examples: int, buffer_portion_size: int, task: int) -> int:
    return num_seen_examples % buffer_portion_size + task * buffer_portion_size