#!/usr/bin/env bash
# GPU worker, invoked only by the D controller after a verified stop reservation.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${D_DEADLINE:?missing verified worker deadline}"
[[ "$D_DEADLINE" =~ ^[0-9]+$ ]]
mkdir -p logs state experiments/d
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
echo "$D_DEADLINE" >state/worker_deadline
stage(){
    local name=$1
    shift
    if [[ -s state/$name.ok ]]; then return 0; fi
    echo "$name" >state/current
    for attempt in 1 2; do
        left=$((D_DEADLINE-$(date +%s)))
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
export PYTHONPATH="$PWD"
echo preflight >state/current
python scripts/b2_worker.py gpu
sha256sum -c configs/b2/SHA256SUMS
sha256sum -c configs/b2/VISUAL.sha256
sha256sum -c configs/d/b2.sha256
stage integrity python scripts/b2_verify.py --scan --verify
stage setup python scripts/d_worker.py prepare
mkdir -p experiments/d/config
python -m pip freeze >state/packages.txt
cp revision state/packages.txt configs/b2/* outputs/b2/*.yaml experiments/d/config/
for seed in 42 123 2026; do
    for name in f1_$seed f2_$seed; do
        stage train_$name python scripts/d_worker.py train "$name"
    done
done
for seed in 42 123 2026; do
    for name in b$seed f1_$seed f2_$seed; do
        dir=experiments/d/$name
        stage val_$name python scripts/run_baseline.py --dataset-config outputs/b2/dataset.yaml --baseline-config "outputs/b2/$name.yaml" --split val
        stage speed_$name python scripts/d_worker.py speed "$name"
        stage kitti_$name python scripts/b2_kitti.py --pred "$dir/predictions_val.pkl" --ids configs/b2/val_ids.txt --out "$dir/kitti.json"
    done
done
stage report python scripts/d_eval.py
echo backup_pending >state/current
find experiments/d -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >results.sha256
sha256sum --quiet -c results.sha256
date -u >state/complete
