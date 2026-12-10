#!/bin/bash
# Third driver: after run_rest.sh, measure the CPU timings alone, then assemble the deliverables.
set -u
cd ${DCH_WORK}/v4_controls
source ~/miniconda3/etc/profile.d/conda.sh; conda activate stc
export PYTHONDONTWRITEBYTECODE=1
LOG=work/logs
until grep -q ALL_REST_DONE $LOG/rest.log 2>/dev/null; do sleep 30; done
python timing_cpu.py > $LOG/timing_cpu.log 2>&1; echo "$(date -Is) timing_cpu rc=$?" >> $LOG/final.log
python assemble.py > $LOG/assemble.log 2>&1; echo "$(date -Is) assemble rc=$?" >> $LOG/final.log
echo "$(date -Is) ALL_FINAL_DONE" >> $LOG/final.log
