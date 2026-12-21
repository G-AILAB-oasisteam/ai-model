#!/usr/bin/env bash
# CPU replay in a new directory. Requires the original local, trusted B2 backup.
set -euo pipefail
# Parse the entire run before starting lengthy CPU jobs.
{
cd "$(dirname "$0")/.."
root="$PWD"
py="$root/.venv/bin/python"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c docs/c/manifest.sha256
if [[ "${1:-}" == "--verify" ]]; then exit 0; fi
[[ $# -eq 0 ]]
mkdir -p outputs
dest=$(mktemp -d "$root/outputs/c-run.XXXXXXXX")
echo "$dest"
rev=$(git rev-parse HEAD)
git archive "$rev" scripts src configs tests docs/b2 pytest.ini | tar -xf - -C "$dest"
echo "$rev" >"$dest/revision"
cd "$dest"
mkdir -p docs/c outputs
ln -s "$root/data" data
ln -s "$root/yolo11n.pt" yolo11n.pt
ln -s "$root/outputs/b2-backup" outputs/b2-backup
export MPLCONFIGDIR="$dest/mpl"
for stage in audit quality rank features direction boundary equal masks compare; do
    echo "$stage" >current
    "$py" "scripts/c_$stage.py" >"$stage.log" 2>&1
    echo "$stage" >>completed
done
"$py" -m pytest -q tests/test_c_*.py >tests.log 2>&1
shasum -a 256 docs/c/* >generated.sha256
shasum -a 256 -c generated.sha256
(cd "$root" && "$py" scripts/c_compare.py --compare "$dest")
echo complete >current
}
