"""Training-only P3 auxiliary loss. No hooks, model mutations or inference path."""
import numpy as np
import torch
import torch.nn.functional as F
from scripts.c_boundary import mass


def region_maps(boxes, ignore, shape=(80, 80), seed=42):
    """Return raw P3 cell areas per Car in augmented input coordinates (xyxy)."""
    h, w = shape
    boxes, ignore = [np.asarray(b, float).reshape(-1, 4) for b in (boxes, ignore)]
    for b in (boxes, ignore):
        if not (np.isfinite(b).all() and (b >= 0).all() and (b[:, 2:] > b[:, :2]).all()
                and (b[:, 2:] <= [8*w, 8*h]).all()):
            raise ValueError('Expected clipped, finite, nonempty xyxy boxes')
    maps = {}
    for name in ('foreground', 'edge', 'exclusive', 'selective'):
        width = 4 if name in ('edge', 'selective') else 8*max(h, w)
        a = np.zeros((len(boxes), h, w))
        for j, box in enumerate(boxes):
            blockers = (np.vstack([np.delete(boxes, j, axis=0), ignore])
                        if name in ('exclusive', 'selective') else np.empty((0,4)))
            cells, _ = mass(box, blockers, width=width)
            for (x, y), v in cells.items():
                a[j, int(y), int(x)] = v
        if len(a):
            maximum = a.max(0)
            winner = np.abs(a-maximum) < 1e-9
            a *= winner & (winner.sum(0)==1)
        maps[name] = a
    # Keep each selective GT's budget and ownership. Redistribute inside its
    # full unblocked box using unused cells first where ownership permits.
    rng = np.random.default_rng(seed)
    rand = np.zeros_like(maps['selective'])
    taken = maps['selective'].sum(0)>0
    for j in rng.permutation(len(boxes)):
        original = maps['selective'][j]
        capacity = maps['exclusive'][j].copy()
        capacity[taken] = 0
        capacity += original
        weights = capacity.ravel()
        idx = rng.permutation(np.flatnonzero(weights))
        remaining = original.sum() - np.r_[0., weights[idx].cumsum()][:-1]
        rand[j].ravel()[idx] = np.minimum(weights[idx], remaining.clip(min=0))
        taken |= rand[j]>0
    maps['random'] = rand
    return maps


def reduce_mask(maps, mode, heights, occlusions, common=False):
    """Return cell weights and contributing unit count for one image."""
    template = maps['selective']
    heights, occlusions = np.asarray(heights), np.asarray(occlusions)
    if heights.shape != (len(template),) or occlusions.shape != heights.shape:
        raise ValueError('Original Car attributes must follow transformed box order')
    if mode == 'global':
        return np.full(template.shape[1:], 1./np.prod(template.shape[1:])), 1
    area = maps['foreground' if mode == 'size' else mode]
    allowed = (heights < 40)
    if mode != 'size':
        allowed &= np.isin(occlusions, [1,2])
    if common:
        for m in maps.values():
            allowed &= m.sum((1,2))>0
    keep = area[allowed & (area.sum((1,2))>0)]
    return (keep / keep.sum((1,2),keepdims=True)).sum(0), len(keep)


def auxiliary(student, teacher, masks):
    """Batch reduction over contributing GTs (images for global control)."""
    if student.ndim != 4 or student.shape != teacher.shape or len(masks) != len(student):
        raise ValueError('Expected paired BCHW P3 tensors and one mask per image')
    weights = torch.as_tensor(np.stack([w for w,_ in masks]), device=student.device,
                              dtype=torch.float32)
    if weights.shape != student[:,0].shape:
        raise ValueError('P3 spatial size mismatch')
    loss = 1-F.cosine_similarity(student.float(), teacher.detach().float(), dim=1)
    return (weights*loss).sum()/max(1,sum(n for _,n in masks))
