"""CPU cross-check of trusted validation caches and remote report, without modifying backups."""
from pathlib import Path
import pickle
import tempfile
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.d_launch import MODELS
from scripts.d_eval import report
from scripts.d_kitti import valid_for_kitti
from scripts.b2_kitti import evaluate
import json


def main():
    with tempfile.TemporaryDirectory(dir='outputs') as dest:
        root=Path(dest)
        for model in MODELS:
            src=Path('outputs/d-backup/experiments/d')/model
            folder=root/model
            folder.mkdir()
            for f in ('predictions_val.pkl','speed.json'):
                (folder/f).symlink_to((src/f).resolve())
            raw=pickle.loads((src/'predictions_val.pkl').read_bytes())
            if model.startswith('b'):
                old=Path('outputs/b2-backup/experiments/b2')/model/'predictions_val.pkl'
                prev=pickle.loads(old.read_bytes())
                assert set(raw)==set(prev)
                for fid,record in raw.items():
                    for key in ('car_boxes','car_conf'):
                        np.testing.assert_array_equal(record[key],prev[fid][key])
            clean,counts=valid_for_kitti(raw)
            result=evaluate(clean,ids=Path('configs/b2/val_ids.txt').read_text().split())
            remote=json.loads((src/'kitti.json').read_text())
            for k in ['easy','moderate','hard']:
                np.testing.assert_allclose(result[k],remote[k],rtol=1e-6,atol=1e-7)
            assert counts['zero_area']==remote['zero_area']
            (folder/'kitti.json').write_text(json.dumps(result))
        report(root)
        for file in sorted(Path('docs/d/results').glob('*.csv')):
            pd.testing.assert_frame_equal(pd.read_csv(file),pd.read_csv(root/'report'/file.name),
                                          rtol=1e-6,atol=1e-7)
            print(file.name,'OK')


if __name__=='__main__':
    main()
