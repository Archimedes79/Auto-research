#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gcar
W=/mnt/c/Linux/auto-research
D=$W/temp/bu_junctions
export PYTHONPATH=$W/problems:$W/autoresearch:$W
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= MPLCONFIGDIR=/tmp/mpl_bu
cd $W/problems/lane_center
nice -n 19 python -P $D/view.py $D/out/view "$@" 2>&1 | tail -n 25
