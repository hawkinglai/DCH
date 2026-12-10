#!/bin/bash
# Full-bank stream: ImageNet 8 shards (two per GPU, sequential), then iNat 6 shards; GPUs 0-3 only.
cd ${DCH_WORK}/final_round
source ~/miniconda3/etc/profile.d/conda.sh; conda activate stc
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
L=stream/logs; mkdir -p $L
for g in 0 1 2 3; do (python f_stream.py imnet $g 8 $g > $L/imnet_$g.log 2>&1; python f_stream.py imnet $((g+4)) 8 $g > $L/imnet_$((g+4)).log 2>&1) & done; wait
echo "imnet stage finished $(date -Is)" >> $L/driver.log
for g in 0 1 2 3; do python f_stream.py inat $g 6 $g > $L/inat_$g.log 2>&1 & done; wait
for g in 4 5; do python f_stream.py inat $g 6 $((g-4)) > $L/inat_$g.log 2>&1 & done; wait
echo "inat stage finished $(date -Is)" >> $L/driver.log
