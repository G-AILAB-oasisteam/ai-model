"""Audit mask eligibility independently of TP status, all Validation objects."""
import numpy as np
import pandas as pd
from scripts.f_features import targets, geometry, region_maps


def main():
    meta = pd.read_csv('data/metadata/objects_metadata.csv',dtype={'image_id':str})
    sizes = meta.drop_duplicates('image_id').set_index('image_id')
    rows = []
    for fid,_,g,ig,sets,_ in targets():
        if not len(g):
            continue
        im = sizes.loc[fid]
        a,b = geometry((im.img_h,im.img_w),640)
        def transform(x):
            return (x.reshape(-1,2)*a+b).reshape(-1,4)
        maps = region_maps(transform(g),transform(ig))
        assert np.allclose(maps['random'].sum((1,2)),maps['selective'].sum((1,2)))
        for i,box in enumerate(g):
            level = next(k for k in range(4) if sets[f'L{k}'][i])
            h = box[3]-box[1]
            rows.append(dict(level=level,height='tiny' if h<25 else 'mid' if h<40 else 'large',
                             n=1,**{k:int(v[i].any()) for k,v in maps.items()}))
    assert len(rows)==4385
    tab = pd.DataFrame(rows).groupby(['level','height']).sum()
    tab.to_csv('docs/f/coverage.csv')
    print(tab)


if __name__=='__main__':
    main()
