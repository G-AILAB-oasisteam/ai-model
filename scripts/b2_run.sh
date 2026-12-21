#!/usr/bin/env bash
# GPU worker, invoked only by the B2 controller after a verified stop reservation.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${B2_DEADLINE:?missing verified worker deadline}"
[[ "$B2_DEADLINE" =~ ^[0-9]+$ ]]
mkdir -p logs state experiments/b2
exec 9>state/lock
flock -n 9 || exit 75
[[ ! -s state/complete ]] || exit 0
if [[ -e state/failed ]]; then mv state/failed "state/failed.$(date +%s)"; fi
echo $$ >state/pid
echo bootstrap >state/current
failure(){
    code=$?
    if (( code!=0 )); then
        echo "$(date -u) $(cat state/current) exit=$code" >state/failed
    fi
}
trap failure EXIT
export PATH="$PWD/.venv/bin:$PATH"
export MPLBACKEND=Agg OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export YOLO_CONFIG_DIR="$PWD/outputs/b2/ultra"
mkdir -p "$YOLO_CONFIG_DIR"
echo "$B2_DEADLINE" >state/worker_deadline
stage(){
    local name=$1
    shift
    if [[ -s state/$name.ok ]]; then return 0; fi
    echo "$name" >state/current
    for attempt in 1 2; do
        left=$((B2_DEADLINE-$(date +%s)))
        (( left > 60 )) || return 124
        echo "$(date -u) $name attempt=$attempt remaining=$left" >>logs/events
        if timeout -k 45 "$left" "$@" >>"logs/$name.log" 2>&1; then
            date -u >"state/$name.ok"
            return 0
        else
            echo "$(date -u) $name failed=$?" >>logs/events
        fi
        sleep 8
    done
    return 1
}
# Repeat preflight on every restart, even when an earlier stage has finished.
echo preflight >state/current
python scripts/b2_worker.py gpu
sha256sum -c configs/b2/SHA256SUMS
sha256sum -c configs/b2/VISUAL.sha256
python scripts/b2_verify.py --scan --verify
python scripts/b2_worker.py prepare
python -m pip freeze >state/packages.txt
cp revision state/source
mkdir -p experiments/b2/config
cp configs/b2/* outputs/b2/*.yaml state/source state/packages.txt experiments/b2/config/
for model in a2 b42 b123 b2026; do
    dir="experiments/b2/$model"
    if [[ $model != a2 ]]; then
        stage "train_$model" python scripts/b2_worker.py train --seed "${model#b}"
    fi
    flags=(--dataset-config outputs/b2/dataset.yaml --baseline-config "outputs/b2/$model.yaml")
    stage "val_$model" python scripts/run_baseline.py "${flags[@]}" --split val
    stage "predict_$model" python scripts/run_baseline.py "${flags[@]}" --split test --benchmark
    stage "evaluate_$model" python scripts/evaluate_baseline.py "${flags[@]}" --split test
    stage "official_$model" python scripts/b2_kitti.py --pred "$dir/predictions_test.pkl" --ids configs/b2/test_ids.txt --out "$dir/kitti.json"
    stage "strata_$model" python scripts/b2_strata.py --model "$model"
done
stage trace python scripts/b2_worker.py trace
for model in b42 b123 b2026; do
    dir="experiments/b2/$model"
    stage "diagnose_$model" python scripts/diagnose.py --weights "$dir/full/weights/best.pt" --out "$dir/diagnostics" --dataset-config outputs/b2/dataset.yaml
done
stage tables python scripts/b2_strata.py
stage stats python scripts/b2_stats.py
echo verify >state/current
find experiments/b2 -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >results.sha256
sha256sum --quiet -c results.sha256
echo backup_pending >state/current
date -u >state/complete
