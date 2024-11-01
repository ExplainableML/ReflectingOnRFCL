# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from continuum.datasets import ImageFolderDataset, _ContinuumDataset
from torchvision import transforms


class ImageNetA(ImageFolderDataset):
    """ImageNet-R dataset.
    - 200 classes
    """
    def __init__(self, root_path, train: bool = True, **kwargs):
        self.train = train
        data_path = root_path + "/imagenet-a" + ("/train" if train else "/test")

        super().__init__(data_path, **kwargs)

    @property
    def transformations(self):
        """Default transformations if nothing is provided to the scenario."""
        if self.train:
            return [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        else:
            return [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]


