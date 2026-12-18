#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gcar
D=/mnt/c/Linux/auto-research/temp/bu_junctions
cd $D && nice -n 19 python -P rows_tab.py "$@"
