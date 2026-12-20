#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p state logs
if [[ ${1:-} != worker ]]; then
  exec 9>state/lock
  flock -n 9 || exit 75
  if [[ ! -s state/deadline ]]; then
    echo $(( $(date +%s) + 144000 - $(ps -p 1 -o etimes=) )) >state/deadline
  fi
  left=$(( $(cat state/deadline) - $(date +%s) ))
  ((left > 0)) || exit 124
  exec timeout -k 60 "$left" bash scripts/research.sh worker
fi
source .venv/bin/activate
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo $$ >state/pid
monitor(){
  while true; do
    elapsed=$(ps -p 1 -o etimes=)
    echo "$(date -u +%FT%TZ) $(cat state/current 2>/dev/null || true) $(awk -v s="$elapsed" 'BEGIN{print s/3600,s*.90/3600}') $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >>logs/usage.log
    sleep 60
  done
}
monitor & mon=$!
trap 'kill "$mon" || true' EXIT
stage(){
  local name=$1
  shift
  [[ ! -f state/$name.ok ]] || return 0
  echo "$name" >state/current
  for attempt in 1 2; do
    echo "$(date -u) $name $attempt" >>logs/events
    if "$@" >>"logs/$name.log" 2>&1; then
      date -u >"state/$name.ok"
      return 0
    fi
    echo "$(date -u) failed $name $attempt" >>logs/events
    sleep 10
  done
  return 1
}
full(){
  local ckpt=experiments/yolo11n_finetune/full/weights/last.pt
  if [[ -s $ckpt ]]; then
    python scripts/train_baseline.py --resume "$ckpt"
  else
    python scripts/train_baseline.py --run
  fi
}
echo transfer > state/current
until [[ -s state/upload.ok ]]; do sleep 15; done
pip freeze >state/packages.txt
stage checksum sha256sum --quiet -c inputs.sha256
stage prepare python scripts/prepare_dataset.py
stage split sha256sum --quiet -c inputs.sha256
stage validate python scripts/validate_dataset.py
stage verifyA python scripts/verify_experiment_a.py
grep -q 'cross-check vs saved: True' logs/verifyA.log
stage smoke python scripts/smoke_test.py
stage calibration python scripts/train_baseline.py --calibrate
stage train full
sed 's|experiments/yolo11n_baseline|experiments/a_cuda|;s/device: mps/device: cuda/' configs/baseline.yaml > configs/a_cuda.yaml
for cfg in a_cuda baseline_finetuned; do
  stage predict_$cfg python scripts/run_baseline.py --baseline-config configs/$cfg.yaml --split test --benchmark
  stage eval_$cfg python scripts/evaluate_baseline.py --baseline-config configs/$cfg.yaml --split test
done
stage compare python scripts/compare_experiments.py --exp-a experiments/a_cuda
stage diagnostics python scripts/diagnose.py --weights experiments/yolo11n_finetune/full/weights/best.pt
stage stats python scripts/stat_report.py --exp-a experiments/a_cuda
stage report python scripts/research_report.py
find configs experiments scripts src -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum >results.sha256
sha256sum --quiet -c results.sha256
echo backup_pending >state/current
date -u >state/complete
