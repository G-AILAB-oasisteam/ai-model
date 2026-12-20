#!/usr/bin/env bash
# Local macOS controller. Invoke from repository root after loading pod variables.
set -euo pipefail
: "${RESEARCH_IP:?}" "${RESEARCH_PORT:?}" "${RESEARCH_POD:?}"
remote(){
  ssh -F /dev/null -o IdentitiesOnly=yes -o PasswordAuthentication=no -o BatchMode=yes -o ConnectTimeout=15 \
    -i ~/.ssh/runpod_yolo -p "$RESEARCH_PORT" "root@$RESEARCH_IP" "cd /workspace/ai-model && $1"
}
backup="outputs/backup-$RESEARCH_POD"
mkdir -p "$backup"
while ! remote "test -s state/complete && test -s results.sha256"; do
  sleep 120
done
remote 'sha256sum --quiet -c results.sha256 && tar -cf - state logs setup.log driver.log inputs.sha256 results.sha256 configs scripts src experiments' | tar -xf - -C "$backup"
verify(){
  (cd "$backup" && shasum -a 256 -c results.sha256 >verified.log &&
    test -s experiments/comparison/research_report.md &&
    test -s experiments/yolo11n_finetune/full/weights/best.pt &&
    test -s experiments/yolo11n_finetune/full/weights/last.pt)
}
verify
date -u >"$backup/verified"
# Require reviewed outputs and closed experiment issues before any stop action.
while ! test -s "$backup/reviewed"; do sleep 30; done
head=$(git rev-parse HEAD)
test "$head" = "$(cat "$backup/reviewed")"
test "$head" = "$(git ls-remote origin refs/heads/experiment | cut -f1)"
for i in 18 19 20; do
  test "$(gh issue view "$i" --json state --jq .state)" = CLOSED
done
git show HEAD:experiments/comparison/research_report.md | cmp - "$backup/experiments/comparison/research_report.md"
verify
remote 'test -s state/complete && sha256sum --quiet -c results.sha256'
PYTHONPATH=scripts python3 - <<'PY'
from pod_guard import api, identify
import time
pod = identify()
if pod["locked"] or "stop" not in pod["actions"]:
    raise RuntimeError("Stop unavailable")
api("pods/"+pod["id"]+"/action","POST",{"action":"stop"})
for _ in range(30):
    time.sleep(5)
    data=api("pods/"+pod["id"])
    if data.get("pod",data)["status"] in {"STOPPED","EXITED"}:
        print("Stop verified")
        break
else:
    raise RuntimeError("Stop status unconfirmed")
PY
