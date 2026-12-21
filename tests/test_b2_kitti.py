import shutil

import pytest
from scripts.b2_kitti import DEVKIT, evaluate


def test_split_guard():
    with pytest.raises(ValueError):
        evaluate({'000001':{}},ids=['000002'])


@pytest.mark.skipif(not DEVKIT.exists() or not shutil.which('c++'),reason='local KITTI devkit and c++ required')
def test_official_image_evaluator(tmp_path):
    # 80 images, high-scoring Van + DontCare matches must not affect AP.
    pred={}
    for i in range(80):
        fid=f'{i:06}'
        (tmp_path/f'{fid}.txt').write_text(''.join(
            f'{name} 0 0 0 {x} 0 {x+w} 80 1 1 1 0 0 0 0\n'
            for name,x,w in [('Car',0,80),('Van',100,80),('DontCare',200,300)]))
        pred[fid]=dict(car_conf=[.99,.98,.9], car_boxes=[
            [100,0,180,80],[200,0,280,80],[0,0,80,80]])
    metrics=evaluate(pred,tmp_path)
    for level in ['easy','moderate','hard']:
        assert metrics[level]==1.0
        assert metrics['precision'][level]==[1.0]*41
