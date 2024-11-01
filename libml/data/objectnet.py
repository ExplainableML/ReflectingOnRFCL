# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

import os
from typing import Tuple, Union

import numpy as np
from continuum.datasets import ImageFolderDataset, _ContinuumDataset
from continuum.tasks import TaskType
from torchvision import transforms


class ObjectNet(_ContinuumDataset):
    """ObjectNet dataset.
    - 200 classes
    """
    def __init__(self, data_path, train_list_root='./data', **kwargs):
        super().__init__(data_path, **kwargs)

        filename = "train.txt" if self.train else "test.txt"
        self.data_subset = os.path.join(train_list_root, filename)

    @property
    def transformations(self):
        """Default transformations if nothing is provided to the scenario."""
        return [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]

    @property
    def data_type(self) -> TaskType:
        return TaskType.IMAGE_PATH

    def get_data(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, Union[np.ndarray, None]]:
        data = self._parse_subset(self.data_subset, train=self.train)  # type: ignore
        return (*data, None)

    def _parse_subset(
        self,
        subset: Union[Tuple[np.array, np.array], str, None],
        train: bool = True,
    ) -> Tuple[np.array, np.array]:
        if not isinstance(subset, str):
            return subset

        x, y = [], []
        with open(subset, "r") as f:
            for line in f:
                split_line = line.split(" ")
                path = split_line[0].strip()
                path = path.replace("./train/", "")
                path = path.replace("./test/", "")
                x.append(os.path.join(self.data_path, path))
                y.append(int(split_line[1].strip()))
        x, y = np.array(x), np.array(y)
        print(f"Loaded {len(x)} images from {subset}")
        return x, y
