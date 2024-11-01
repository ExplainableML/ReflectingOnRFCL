# -*- coding: utf-8 -*-
"""
This script was adapted from the original file in https://github.com/gqk/LAE and is licensed under the MIT License.
For more details, see the LICENSE file in the root directory of this repository.

(c) 2024 Lukas Thede
"""


import torchvision.transforms as T

IMGNET_MEAN = [0.485, 0.456, 0.406]
IMGNET_STD = [0.229, 0.224, 0.225]

VIT_MEAN = [0.5, 0.5, 0.5]
VIT_STD = [0.5, 0.5, 0.5]


def build_imagenet_transform(
    train: bool = True, query: bool = False,
    interpolation: T.InterpolationMode = T.InterpolationMode.BILINEAR,
    norm: bool = False,
):
    transforms = [T.ToTensor()]
    if norm:
        transforms.append(T.Normalize(mean=IMGNET_MEAN, std=IMGNET_STD))

    if train:
        if query:
            train_transforms = [
                #T.ToPILImage(),
                T.RandomResizedCrop(224, interpolation=interpolation),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),
            ]
            return T.Compose(train_transforms)
        else:
            train_transforms = [
                T.RandomResizedCrop(224, interpolation=interpolation),
                T.RandomHorizontalFlip(),
            ]
            return train_transforms + transforms

    test_transforms = [
        T.Resize(256, interpolation=interpolation),
        T.CenterCrop(224),
    ]
    return test_transforms + transforms
