#!/bin/bash
#SBATCH --cpus-per-task=9
#SBATCH --partition=gpu-2080ti
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --mem=48G
#SBATCH --time=3-00:00
#SBATCH -o /mnt/qb/work/akata/aoq877/lae_codebase/LAE/LOGS/l2p-j-%j.out
#SBATCH --array=1,2,3


python main.py --debug=False --config=experiments/vit_l2p.yaml extends="[base/imagenet-r_order$SLURM_ARRAY_TASK_ID.yaml]"
