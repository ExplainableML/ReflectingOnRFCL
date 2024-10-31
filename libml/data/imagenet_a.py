import os
from typing import Tuple, Union

import numpy as np
from continuum.datasets import ImageFolderDataset, _ContinuumDataset
from continuum.download import download, untar
from continuum.tasks import TaskType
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


