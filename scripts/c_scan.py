"""Local signature screening. Never print matched contents."""
import re
import subprocess as sp
import sys
from pathlib import Path

pattern = re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[\w]{50,}|AKIA[A-Z0-9]{16}|rpa_[A-Za-z0-9_-]{25,}|(?:password|api_key|token)\s*[:=]\s*["\x27][\w-]{20,}',re.I)


def main():
    hits = total = 0
    if '--history' in sys.argv:
        ids = sp.check_output(['git','rev-list','--objects','--all','--no-object-names'])
        proc = sp.Popen(['git','cat-file','--batch'], stdin=sp.PIPE, stdout=sp.PIPE)
        for oid in ids.splitlines():
            proc.stdin.write(oid+b'\n')
            proc.stdin.flush()
            size = int(proc.stdout.readline().split()[-1])
            hits += bool(pattern.search(proc.stdout.read(size+1)))
            total += 1
        proc.stdin.close()
        assert proc.wait() == 0
    for name in sp.check_output(['git','diff','--cached','--name-only','-z']).split(b'\0'):
        if not name:
            continue
        data = sp.check_output(['git','show',':'+name.decode()])
        assert len(data)<2_000_000 and Path(name.decode()).suffix in {'.md','.json','.py','.csv','.pdf','.png','.sh','.sha256'}
        hits += bool(pattern.search(data))
        total += 1
    print('objects',total,'flagged',hits)
    if hits:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
