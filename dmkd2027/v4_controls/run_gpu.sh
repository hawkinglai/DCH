#!/bin/bash
# Sequential GPU stages for the v4 controls (one stage at a time, so the timed clean passes run alone on the GPUs).
set -u
cd ${DCH_WORK}/v4_controls
source ~/miniconda3/etc/profile.d/conda.sh; conda activate stc
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
LOG=work/logs; mkdir -p $LOG
stage() {  # name nsh args... ; shard s runs on GPU s
  local name=$1; shift; local nsh=$1; shift
  for s in $(seq 0 $((nsh-1))); do python gpu_stream.py "$@" $s $nsh $s > $LOG/${name}_$s.log 2>&1 & done
  wait
  echo "$(date -Is) stage $name done" >> $LOG/driver.log
}
echo "$(date -Is) start" >> $LOG/driver.log
python gpu_stream.py check >> $LOG/driver.log 2>&1
python gpu_stream.py deltas imnet 0 > $LOG/deltas_imnet.log 2>&1; echo "$(date -Is) deltas imnet done" >> $LOG/driver.log
stage imnet_clean 8 loo imnet clean
stage imnet_extras 8 loo imnet extras
python gpu_stream.py val 0 > $LOG/val.log 2>&1 &
python gpu_stream.py oofdeltas 1 > $LOG/oofdeltas.log 2>&1 &
wait; echo "$(date -Is) val + oofdeltas done" >> $LOG/driver.log
stage oof 8 oof
python gpu_stream.py deltas inat 0 > $LOG/deltas_inat.log 2>&1; echo "$(date -Is) deltas inat done" >> $LOG/driver.log
stage inat_clean 6 loo inat clean
stage inat_extras 6 loo inat extras
echo "$(date -Is) ALL_GPU_DONE" >> $LOG/driver.log
