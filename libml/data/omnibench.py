# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""

from continuum.datasets import ImageFolderDataset, _ContinuumDataset
from torchvision import transforms


class OmniBench(ImageFolderDataset):
    """Omnibench dataset.
    - 300 classes
    """
    def __init__(self, root_path, train: bool = True, **kwargs):
        self.train = train
        data_path = root_path + "/omnibenchmark" + ("/train" if train else "/test")

        super().__init__(data_path, **kwargs)

    """ 
    def get_data(self) -> Tuple[np.ndarray, np.ndarray, Union[None, np.ndarray]]:
        self.dataset = torchdata.ImageFolder(self.data_path)
        x, y, t = self._format(self.dataset.imgs)
        self.list_classes = np.unique(y)
        min_samples = min([np.sum(y == i) for i in self.list_classes])
        if self.train:
            indices = np.array([np.where(y == i)[0][:min_samples] for i in self.list_classes]).flatten()
            x, y = x[indices], y[indices]
            if t is not None:
                t = t[indices]
        return x, y, t
    """

    @property
    def transformations(self):
        """Default transformations if nothing is provided to the scenario."""
        if self.train:
            return [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        else:
            return [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]


