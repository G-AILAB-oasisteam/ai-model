"""Qualitative GT-vs-Prediction visualization (Section 9).
Green=True Positive, Red=False Negative, Blue=False Positive."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np

GREEN = (0, 170, 0)   # TP   (BGR)
RED = (0, 0, 220)     # FN
BLUE = (220, 0, 0)    # FP


def _draw(img, box, color, label):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), color, -1)
        cv2.putText(img, label, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)


def visualize(im0, gt_items, pred_items, out_path, title=""):
    """gt_items: list of dict(box, status['tp'|'fn'], occ, gid).
       pred_items: list of dict(box, status['tp'|'fp'], conf, pid)."""
    orig = im0.copy()
    annotated = im0.copy()
    for g in gt_items:
        color = GREEN if g["status"] == "tp" else RED
        _draw(annotated, g["box"], color, f"G{g['gid']} occ{g['occ']}")
    for p in pred_items:
        if p["status"] == "fp":
            _draw(annotated, p["box"], BLUE, f"P{p['pid']} {p['conf']:.2f}")
        else:
            _draw(annotated, p["box"], GREEN, f"P{p['pid']} {p['conf']:.2f}")
    h = orig.shape[0]
    sep = np.full((h, 6, 3), 255, np.uint8)
    combo = np.hstack([orig, sep, annotated])
    if title:
        cv2.putText(combo, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combo)


LEGEND = "Green=TP  Red=FN(missed GT)  Blue=FP"
