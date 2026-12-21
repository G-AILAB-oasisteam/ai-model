# Sourced only from g_run.sh, within its exclusive lock.
stage gpu_smoke python -c 'import runpy; t=runpy.run_path("tests/test_g.py"); t["test_gradient"]("cuda")'
for seed in 42 123 2026; do
    stage eval_base$seed python -m scripts.g_eval base$seed
    for size in 640 800; do
        name=b${seed}_$size
        stage cfg_$name python -m scripts.g_reference "$seed" "$size"
        stage val_$name python scripts/run_baseline.py --dataset-config outputs/b2/dataset.yaml --baseline-config "outputs/b2/$name.yaml" --split val
        stage r40_$name python scripts/d_kitti.py "experiments/g/$name"
        stage eval_$name python -m scripts.g_eval "$name"
    done
done
stage diagnose python -m scripts.g_reference diagnose
model control42
stage eval_control42 python -m scripts.g_eval control42
for candidate in pair direct; do
    model "${candidate}42"
    stage eval_${candidate}42 python -m scripts.g_eval "${candidate}42"
    stage select_$candidate python -m scripts.g_eval select "$candidate"
    if [[ $(cat experiments/g/$candidate.decision) == yes ]]; then
        for seed in 42 123 2026; do
            if (( G_DEADLINE-$(date +%s) < 4500 )); then
                echo budget >experiments/g/budget.stop
                break
            fi
            name=${candidate}full$seed
            model "$name"
            stage eval_$name python -m scripts.g_eval "$name"
        done
        break
    fi
done
cp state/extension experiments/g/config/
cp logs/events experiments/g/config/
