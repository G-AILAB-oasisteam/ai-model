"""RunPod's existing SSH PTY proxy transport. No credential changes."""
import base64
import gzip
import shlex
import subprocess
from scripts import b2_launch as b


def remote(pod, command, input=b'', stdout=None):
    pid=b.settings()[0]
    proxy=pod['ssh']['proxy']
    b.require(pid.isalnum() and pod['id']==pid and proxy['host']=='ssh.runpod.io'
              and proxy['username'].startswith(pid+'-'),'Unexpected proxy')
    args=b.ssh_args(pod)[:-3]+['-p','22','-tt',proxy['username']+'@ssh.runpod.io']
    proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def send(line):
        proc.stdin.write(line+b'\n')
        proc.stdin.flush()

    def wait(marker):
        for line in proc.stdout:
            if line.strip()==marker:
                return
        raise subprocess.CalledProcessError(1,args)

    try:
        send(b"stty -echo; unset HISTFILE; printf '\\nD_READY\\n'")
        wait(b'D_READY')
        code='set -eu; test "$RUNPOD_POD_ID" = '+pid+'; '+command
        payload=base64.b64encode(gzip.compress(input))
        script=("set -o pipefail; stty raw -echo; printf '\\nD_SEND\\n'; head -c "
                +str(len(payload))+" | base64 -d | gzip -dc | bash -c "+shlex.quote(code)
                +" 2>/dev/null | base64; rc=$?; printf '\\nD_FINISH_%d\\n' $rc; exit $rc")
        send(('exec bash -c '+shlex.quote(script)).encode())
        wait(b'D_SEND')
        proc.stdin.write(payload)
        proc.stdin.flush()
        output=bytearray()
        for line in proc.stdout:
            s=line.strip()
            if s==b'D_FINISH_0':
                proc.wait(timeout=20)
                return bytes(output)
            if s.startswith(b'D_FINISH_'):
                break
            block=base64.b64decode(s,validate=True)
            if stdout is None:
                output.extend(block)
            else:
                stdout.write(block)
        raise subprocess.CalledProcessError(1,args)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
