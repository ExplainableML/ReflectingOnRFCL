#!/bin/bash

# print info about current job
scontrol show job $SLURM_JOB_ID

# Catch CUDA errors and requeue job
python -c "import torch; [torch.rand(2).to(f'cuda:{i}') for i in range(torch.cuda.device_count())]"
rv=$?
num_requeue=${SLURM_RESTART_COUNT:-0}
if (( rv != 0 && num_requeue < 5 )); then
    echo 'Requeue due to nvidia-smi not returning successfully'
    currExcNodeList=$(scontrol show job $SLURM_JOB_ID | sed -n '/ExcNodeList/s/.*= *//p')
    if [ '$currExcNodeList' != '(null)' ]; then
        newExcNodeList='${currExcNodeList},${SLURM_JOB_NODELIST}'
    else
        newExcNodeList='${SLURM_JOB_NODELIST}'
    fi
    newExcNodeList='${currExcNodeList},${SLURM_JOB_NODELIST}'
    scontrol update job ${SLURM_JOB_ID} ExcNodeList $newExcNodeList
    scontrol requeue $SLURM_JOB_ID
fi