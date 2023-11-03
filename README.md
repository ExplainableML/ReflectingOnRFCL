# <div align="center"><b> Parameter-Efficient Tuning for Continual Learning Codebase </b></div>

This codebase encompasses the continual learning approaches ["Learning to Prompt"](https://arxiv.org/abs/2112.08654) (L2P), ["DualPrompt"](https://arxiv.org/abs/2204.04799) (DP), and ["Learning-Accumulation-Ensemble"](https://arxiv.org/abs/2303.10070) (LAE). 
<div align="center">

<img src='image/l2p.png' width="80%" />

*Learning to Prompt for Continual Learning*

<img src='image/dp.png' width="80%" />

*DualPrompt: Complementary Prompting for Rehearsal-free Continual Learning*

<img src='image/lae.png' width="80%" />

*A Unified Continual Learning Framework with General Parameter-Efficient Tuning*

</div>


## Installation

- Install all dependencies via `pip`
    ```shell
    pip install -r requirements.txt
    ```

    :warning: Remove `torch` and `torchvision` from `requirements.txt` first if another version of pytorch have already installed.

## Dataset

1. Create a dataset root diretory, _e.g._, `data`.
2. `CIFAR100` and `ImageNet-R` datasets will be automatically downloaded, while [`DomainNet`](https://ai.bu.edu/M3SDA) requires manual download.
3. Overview of dataset root diretory

    ```shell
    ├── cifar100
    │   └── cifar-100-python
    ├── domainnet
    │   ├── clipart
    │   ├── infograph
    │   ├── painting
    │   ├── quickdraw
    │   ├── real
    │   └── sketch
    └── imagenet-r
        ├── imagenet-r
        ├── train_list.txt
        └── val_list.txt
    ```

    :warning: The **train-validation split of ImageNet-R dataset** are consistent with the [L2P JAX code](https://github.com/google-research/l2p), replace the `train_list.txt` and `val_list.txt` with [train_list_coda-p.txt](https://github.com/gqk/LAE/files/12387932/train_list_coda-p.txt) and [val_list_coda-p.txt](https://github.com/gqk/LAE/files/12387934/val_list_coda-p.txt) if you want to use the train-validation splitation of [CODA-Prompt](https://github.com/GT-RIPL/CODA-Prompt).

## Experiment

- Config files for the different approaches are stored in `config/experiments`.
- To run experiments on either CIFAR100 or ImageNet-r execute

    ```shell
    python main.py --config=experiments/vit_<approach>.yaml extends="[base/<dataset>_order1.yaml]"
    ```

## Acknowledgement

- Official LAE implementation [LAE](https://github.com/gqk/LAE)
- PyTorch implementation of [L2P](https://github.com/JH-LEE-KR/l2p-pytorch) and [DualPrompt](https://github.com/JH-LEE-KR/dualprompt-pytorch).
- JAX implementation of L2P and DualPrompt: https://github.com/google-research/l2p.
- [CODA-Prompt ](https://github.com/GT-RIPL/CODA-Prompt), state-of-the-art work from CVPR 2023.
- [ESN](https://github.com/iamwangyabin/ESN), state-of-the-art work from AAAI 2023.
- [Continumm](https://github.com/Continvvm/continuum), awesome data loading library for Continual Learning.

