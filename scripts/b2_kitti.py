"""KITTI 2D Car R40 for a trusted local YOLO cache, using the official evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import re
import subprocess
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEVKIT = ROOT / 'outputs/review/devkit.zip'
SHA = 'ce0b76b69c0c5f89690a0d65b7302bbbdb962a0c7e8aba6efc7050d1b04b4cf1'

# Replace only the benchmark server's file loop and plotting. No 3D/BEV dependencies.
DRIVER = r"""
int main() {
    initGlobals();
    vector<vector<tGroundtruth>> gt;
    vector<vector<tDetection>> det;
    string path;
    while (getline(cin,path)) {
        bool ok=false;
        gt.push_back(loadGroundtruth(path,ok));
        if (!ok) return 2;
        int n;
        if (!(cin>>n)) return 3;
        det.emplace_back();
        for(int j=0;j<n;j++){
            double a,b,c,d,s;
            if (!(cin>>a>>b>>c>>d>>s)) return 4;
            det.back().emplace_back("Car",a,b,c,d,-10,s);
        }
        string rest;
        getline(cin,rest);
    }
    for(auto difficulty:{EASY,MODERATE,HARD}){
        vector<double> p,aos;
        FILE* ref=tmpfile();
        if(!ref || !eval_class(ref,nullptr,CAR,gt,det,false,imageBoxOverlap,p,aos,difficulty,IMAGE)) return 5;
        rewind(ref);
        cout.precision(17);
        for(auto value:p) {
            double saved;
            if(fscanf(ref,"%lf",&saved)!=1 || fabs(saved-value)>0.00000051) return 6;
            cout << value << " ";
        }
        cout << endl;
        fclose(ref);
    }
}
"""


def evaluate(pred, labels=ROOT/'data/training/label_2', devkit=DEVKIT, ids=None):
    if not pred or (ids is not None and sorted(pred) != sorted(ids)):
        raise ValueError('Empty cache or unexpected split IDs')
    if hashlib.sha256(devkit.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected KITTI devkit version')
    with zipfile.ZipFile(devkit) as z:
        src=z.read('cpp/evaluate_object.cpp').decode()
    source=('#include <cstdint>\n'+src[:src.index('#include <boost')]
            +src[src.index('using namespace std;'):src.index('// compute polygon')]
            +src[src.index('vector<double> getThresholds'):src.index('void saveAndPlotPlots')]
            +DRIVER)
    lines=[]
    for fid,frame in sorted(pred.items()):
        if not re.fullmatch('[0-9]{6}',fid):
            raise ValueError(fid)
        path=labels/f'{fid}.txt'
        for line in path.read_text().splitlines():
            fields=line.split()
            if fields and (len(fields)!=15 or len(fields[0])>80 or
                           not np.isfinite(np.asarray(fields[1:],float)).all()):
                raise ValueError(path)
            if fields:
                int(fields[2])
        scores=np.asarray(frame['car_conf'],float)
        boxes=np.asarray(frame['car_boxes'],float)
        if scores.ndim!=1 or boxes.shape!=(len(scores),4):
            raise ValueError(fid)
        values=np.column_stack((boxes,scores))
        if not np.isfinite(values).all() or (boxes[:,2:]<=boxes[:,:2]).any():
            raise ValueError(f'invalid prediction {fid}')
        lines.extend([str(path),str(len(scores))])
        lines.extend(' '.join(map(str,row)) for row in values.tolist())
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'evaluate'
        subprocess.run(['c++','-std=c++17','-O2','-x','c++','-','-o',str(exe)],
                       input=source,text=True,check=True)
        result=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',text=True,
                              capture_output=True,check=True,timeout=300)
    curves=np.array([line.split() for line in result.stdout.splitlines()],float)
    if curves.shape!=(3,41) or not np.isfinite(curves).all():
        raise ValueError('Invalid devkit output')
    levels=['easy','moderate','hard']
    return dict(zip(levels,curves[:,1:].mean(axis=1).tolist()),
                precision=dict(zip(levels,curves.tolist())),frames=len(pred),
                metric='KITTI Car 2D AP_R40 IoU 0.7',devkit_sha256=SHA)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--ids',type=Path)
    parser.add_argument('--devkit',type=Path,default=DEVKIT)
    args=parser.parse_args()
    metrics=evaluate(pickle.loads(args.pred.read_bytes()), devkit=args.devkit,
                     ids=args.ids.read_text().split() if args.ids else None)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(metrics,indent=2)+'\n')
    print({k:v for k,v in metrics.items() if k!='precision'})
