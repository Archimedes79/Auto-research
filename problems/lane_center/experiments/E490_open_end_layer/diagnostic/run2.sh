#!/bin/bash
# usage: run.sh <log name> <arguments of junction_causes2.py after the out dir>
# one thread, lowest priority: other chats' tests and trainings share this machine
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gcar
W=/mnt/c/Linux/auto-research
D=$W/temp/bu_junctions
export PYTHONPATH=$W/problems:$W/autoresearch:$W
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
mkdir -p $D/out
LOG=$D/out/$1.log
shift
cd $W/problems/lane_center
nice -n 19 /usr/bin/time -v python -P $D/junction_causes2.py $D/out "$@" > $LOG 2>&1
echo "exit $?" >> $LOG
tail -n 60 $LOG
