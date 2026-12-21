from pathlib import Path
import csv
import hashlib
from itertools import combinations


def test_split_and_hashes():
    p=Path('configs/b2')
    for source in ['SHA256SUMS','VISUAL.sha256']:
        for line in (p/source).read_text().splitlines():
            digest,name=line.split()
            if name.startswith('configs/'):
                assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    rows=list(csv.DictReader((p/'manifest.csv').open()))
    assert len(rows)==len({r['sha256'] for r in rows})==7481
    assert len({(r['drive'],r['frame']) for r in rows})==7481
    assert sum(int(r['cars']) for r in rows)==28742
    groups=[]
    for part,n in [('train',99),('val',21),('test',21)]:
        sub=[r for r in rows if r['split']==part]
        assert [r['image_id'] for r in sub]==(p/(part+'_ids.txt')).read_text().split()
        assert len({r['drive'] for r in sub})==n
        groups.append(sub)
    for a,b in combinations(groups,2):
        for key in ['image_id','drive','sha256']:
            assert not {r[key] for r in a}&{r[key] for r in b}
    assert set((p/'near_test.txt').read_text().split())<set((p/'test_ids.txt').read_text().split())


def test_margins():
    rows=list(csv.DictReader(open('docs/b2/comparison.csv')))
    for method in ['random','split']:
        part=[r for r in rows if r['method']==method]
        for col,n in [('images',7481),('Car',28742),('smallL2',2519),('empty',797)]:
            assert sum(int(r[col]) for r in part)==n
        for r in part:
            assert sum(int(r['L'+str(i)]) for i in range(4))==int(r['Car'])
            assert sum(int(v) for k,v in r.items() if 'px_L' in k)==int(r['Car'])
            assert sum(int(v) for k,v in r.items() if k.startswith('T'))==int(r['Car'])
