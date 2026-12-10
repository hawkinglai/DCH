#!/usr/bin/env bash
# Completely SSH-independent detached supervisor on remote server.
# Safely watches already-running DomainNet DINOv2 shards and GPU0 exp2,
# then completes CLIP + DomainNet confirmation + exp2/exp3/exp1 + ImageNet/iNat21.
set -u
PY=${PYTHON:-python}
RUN=${DCH_WORK}/v3_runs
LOG=$RUN/logs
RES=$RUN/results
DLOG=${DCH_WORK}/frozen_v3/logs
DDATA=${DCH_WORK}/frozen_v3/data/domainnet
DSC=${DCH_WORK}/frozen_v3/data/extract_domainnet.py
mkdir -p "$LOG" "$RES/exp1"

log() { echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG/supervisor.log"; }
log "=== OFFLINE SUPERVISOR STARTED (PID=$$) ==="

# Worker A (GPU 0): ensure exp2 -> exp3 -> exp1_fast9 finish cleanly even if SSH drops
(
  log "[GPU0] Waiting for existing exp2/exp3/exp1 SSH job (if any)..."
  while pgrep -f "[e]xp2_subsampling_and_probe.py|[e]xp3_mismatch_and_3d.py|[e]xp1_exploratory_kappas.py 0 cifar100" >/dev/null 2>&1; do
    sleep 10
  done
  if [ ! -f "$RES/exp2_subsampling_probe.json" ]; then
    log "[GPU0] exp2 JSON missing (SSH likely dropped); running detached exp2..."
    $PY "$RUN/exp2_subsampling_and_probe.py" 0 > "$LOG/exp2_detached.log" 2>&1
    log "[GPU0] exp2_detached exited $?"
  else
    log "[GPU0] exp2 JSON present."
  fi
  if [ ! -f "$RES/exp3_mismatch_3d.json" ]; then
    log "[GPU0] Running detached exp3..."
    $PY "$RUN/exp3_mismatch_and_3d.py" 0 > "$LOG/exp3_detached.log" 2>&1
    log "[GPU0] exp3_detached exited $?"
  else
    log "[GPU0] exp3 JSON present."
  fi
  for ds in cifar100 cub200 aircraft wos 20ng shapenet55 modelnet40 scannet200 places365; do
    if [ ! -f "$RES/exp1/${ds}.json" ]; then
      log "[GPU0] Running detached exp1: $ds"
      $PY "$RUN/exp1_exploratory_kappas.py" 0 "$ds" >> "$LOG/exp1_fast9_detached.log" 2>&1
      log "[GPU0] exp1 $ds exited $?"
    fi
  done
  log "[GPU0] Batch 1 (exp2 + exp3 + exp1 fast-9) ALL DONE."
) &
PID_A=$!

# Worker B (GPUs 1..7): watch DomainNet DINOv2 -> CLIP -> merge -> Confirmation #3 -> ImageNet/iNat21
(
  log "[GPU1-7] Waiting for current DomainNet DINOv2 shards..."
  while pgrep -f "[e]xtract_domainnet.py dinov2" >/dev/null 2>&1; do
    sleep 15
  done
  log "[GPU1-7] All DINOv2 shards exited. Verifying 7 shard files..."
  for s in 0 1 2 3 4 5 6; do
    if [ ! -f "$DDATA/dinov2_shard_${s}of7.npy" ]; then
      log "[GPU1-7] Missing dinov2 shard $s; re-running on GPU $((s+1))"
      $PY "$DSC" dinov2 "$s" 7 "$((s+1))" > "$DLOG/domainnet_dino_${s}_retry.log" 2>&1 &
    fi
  done
  wait

  # Wait briefly in case original SSH parent already started CLIP
  sleep 5
  if ! pgrep -f "[e]xtract_domainnet.py clip" >/dev/null 2>&1; then
    missing_clip=0
    for s in 0 1 2 3 4 5 6; do
      [ -f "$DDATA/clip_shard_${s}of7.npy" ] || missing_clip=1
    done
    if [ "$missing_clip" -eq 1 ] && [ ! -f "$DDATA/clip_train.npy" ]; then
      log "[GPU1-7] Launching DomainNet CLIP 7 shards detached..."
      for s in 0 1 2 3 4 5 6; do
        if [ ! -f "$DDATA/clip_shard_${s}of7.npy" ]; then
          $PY "$DSC" clip "$s" 7 "$((s+1))" > "$DLOG/domainnet_clip_${s}.log" 2>&1 &
        fi
      done
      wait
    fi
  else
    log "[GPU1-7] CLIP already running; waiting..."
    while pgrep -f "[e]xtract_domainnet.py clip" >/dev/null 2>&1; do
      sleep 10
    done
  fi

  if [ ! -f "$DDATA/dinov2_train.npy" ] || [ ! -f "$DDATA/clip_train.npy" ]; then
    log "[GPU1-7] Merging DomainNet features..."
    $PY "$DSC" merge 7 >> "$DLOG/domainnet_merge.log" 2>&1
    log "[GPU1-7] Merge exited $?"
  fi

  if [ ! -f "$RES/confirm_domainnet.json" ]; then
    log "[GPU1-7] Running Confirmation #3: DomainNet (GPU 1)..."
    $PY "$RUN/driver_confirmation.py" domainnet 1 > "$LOG/confirm_domainnet.log" 2>&1
    log "[GPU1-7] Confirmation #3 DomainNet exited $?"
  fi

  # Now fan out heavy exploratory sets across GPUs 1..7 in parallel!
  log "[GPU1-7] Launching parallel exploratory heavy sets: imagenet1k_full + inat21_mpf300 (5 seeds)..."
  [ -f "$RES/exp1/imagenet1k_full.json" ] || ($PY "$RUN/exp1_exploratory_kappas.py" 1 imagenet1k_full > "$LOG/exp1_imnet.log" 2>&1) &
  [ -f "$RES/exp1/inat21_mpf300_0.json" ] || ($PY "$RUN/exp1_exploratory_kappas.py" 2 inat21_mpf300_0 > "$LOG/exp1_inat_s0.log" 2>&1) &
  [ -f "$RES/exp1/inat21_mpf300_1.json" ] || ($PY "$RUN/exp1_exploratory_kappas.py" 3 inat21_mpf300_1 > "$LOG/exp1_inat_s1.log" 2>&1) &
  [ -f "$RES/exp1/inat21_mpf300_2.json" ] || ($PY "$RUN/exp1_exploratory_kappas.py" 4 inat21_mpf300_2 > "$LOG/exp1_inat_s2.log" 2>&1) &
  [ -f "$RES/exp1/inat21_mpf300_3.json" ] || ($PY "$RUN/exp1_exploratory_kappas.py" 5 inat21_mpf300_3 > "$LOG/exp1_inat_s3.log" 2>&1) &
  [ -f "$RES/exp1/inat21_mpf300_42.json" ] || ($PY "$RUN/exp1_exploratory_kappas.py" 6 inat21_mpf300_42 > "$LOG/exp1_inat_s42.log" 2>&1) &
  wait
  log "[GPU1-7] Heavy sets (imagenet1k_full + 5x inat21_mpf300) DONE."
) &
PID_B=$!

wait $PID_A $PID_B
log "=== ALL_SUPERVISED_EXPERIMENTS_COMPLETE ==="
