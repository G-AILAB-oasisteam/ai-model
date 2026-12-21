"""Publish only tracked G code to ongoing run. next.sh is atomic release marker."""
import subprocess
from scripts.g_launch import RUN,settings,describe,check,START,timestamp,run,remote,require

EXT=['scripts/g_eval.py','scripts/g_reference.py','src/models/g_loss.py','tests/test_g.py','scripts/g_next.sh']
if __name__=='__main__':
    pid,vol=settings()
    pod=describe(pid)
    check(pod,pid,vol,pod['startedAt'])
    require(abs(timestamp(pod['startedAt']).timestamp()-float(START.read_text()))<600,'Unexpected pod')
    rev=run('git','rev-parse','HEAD')
    source=subprocess.check_output(['git','archive',rev,*EXT])
    remote(pod,f"""cd {RUN}; test ! -s state/next.sh
    tar --no-same-owner -xf -
    echo {rev} >state/extension
    cp scripts/g_next.sh state/next.tmp
    mv state/next.tmp state/next.sh""",input=source)
