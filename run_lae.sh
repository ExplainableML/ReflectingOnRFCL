#!/bin/bash
#SBATCH --cpus-per-task=9
#SBATCH --partition=gpu-2080ti
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --mem=48G
#SBATCH --time=3-00:00
#SBATCH -o /mnt/qb/work/akata/aoq877/lae_codebase/LAE/LOGS/lae-j-%j.out
#SBATCH --array=1,2,3


python main.py --config=experiments/vit_lae_adapter.yaml extends="[base/imagenet-r_order$SLURM_ARRAY_TASK_ID.yaml]"
