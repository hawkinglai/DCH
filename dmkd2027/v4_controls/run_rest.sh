#!/bin/bash
# Second driver: waits for run_gpu.sh, reruns the validation and OOF stages, then the assembly jobs in dependency order.
set -u
cd ${DCH_WORK}/v4_controls
source ~/miniconda3/etc/profile.d/conda.sh; conda activate stc
export PYTHONDONTWRITEBYTECODE=1
LOG=work/logs
until grep -q ALL_GPU_DONE $LOG/driver.log; do sleep 20; done
echo "$(date -Is) rest start" >> $LOG/rest.log
export OMP_NUM_THREADS=8
python gpu_stream.py val 0 > $LOG/val.log 2>&1; echo "$(date -Is) val done rc=$?" >> $LOG/rest.log
for s in 0 1 2 3 4 5 6 7; do python gpu_stream.py oof $s 8 $s > $LOG/oof_$s.log 2>&1 & done; wait
echo "$(date -Is) oof done" >> $LOG/rest.log
export OMP_NUM_THREADS=4
python r3.py r3a 0 > $LOG/r3a.log 2>&1 &
P3A=$!
python r5_trees14.py trees 1 domainnet,nabirds,dbpedia,cifar100,cub200,places365,aircraft,wos,20ng,shapenet55,modelnet40,scannet200 > $LOG/r5_trees_small.log 2>&1 &
P5=$!
OMP_NUM_THREADS=2 python r2_l2h.py 12 > $LOG/r2.log 2>&1; echo "$(date -Is) r2 done rc=$?" >> $LOG/rest.log
OMP_NUM_THREADS=16 python r_imnet.py > $LOG/r_imnet.log 2>&1; echo "$(date -Is) r_imnet done rc=$?" >> $LOG/rest.log
wait $P3A; echo "$(date -Is) r3a done rc=$?" >> $LOG/rest.log
python r3.py r3b 2 > $LOG/r3b.log 2>&1; echo "$(date -Is) r3b done rc=$?" >> $LOG/rest.log
wait $P5; echo "$(date -Is) r5 small trees done rc=$?" >> $LOG/rest.log
python r5_trees14.py trees 1 imagenet1k_full,inat21_full > $LOG/r5_trees_big.log 2>&1; echo "$(date -Is) r5 big trees done rc=$?" >> $LOG/rest.log
OMP_NUM_THREADS=2 python r5_trees14.py metrics 14 > $LOG/r5_metrics.log 2>&1; echo "$(date -Is) r5 metrics done rc=$?" >> $LOG/rest.log
echo "$(date -Is) ALL_REST_DONE" >> $LOG/rest.log
