"""Convert KITTI labels -> YOLO format and build a per-object metadata table.

- YOLO label line: `cls cx cy w h` normalized to [0,1], ONLY for target classes (Car -> 0).
- Metadata: one row per KITTI object (ALL classes) preserving occlusion/truncation and
  pixel bbox, so evaluation can join predictions back to occlusion level.
Original KITTI files are never modified.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image

from .kitti_parser import KittiObject


def image_size(img_path) -> Tuple[int, int]:
    with Image.open(img_path) as im:
        return im.width, im.height


def kitti_to_yolo_lines(objs: List[KittiObject], img_w: int, img_h: int,
                        target_classes, name_to_idx: Dict[str, int]) -> List[str]:
    lines: List[str] = []
    for o in objs:
        if o.type not in target_classes:
            continue
        # clip corners to image bounds first (truncated boxes may exceed), then normalize
        x1 = min(max(o.x1, 0.0), img_w)
        y1 = min(max(o.y1, 0.0), img_h)
        x2 = min(max(o.x2, 0.0), img_w)
        y2 = min(max(o.y2, 0.0), img_h)
        cx = ((x1 + x2) / 2.0) / img_w
        cy = ((y1 + y2) / 2.0) / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{name_to_idx[o.type]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def object_metadata_rows(image_id: str, objs: List[KittiObject],
                         img_w: int, img_h: int) -> List[dict]:
    rows: List[dict] = []
    for idx, o in enumerate(objs):
        rows.append({
            "image_id": image_id, "object_idx": idx, "type": o.type,
            "truncation": o.truncation, "occlusion": o.occlusion, "alpha": o.alpha,
            "x1": o.x1, "y1": o.y1, "x2": o.x2, "y2": o.y2,
            "bbox_w": o.bbox_w, "bbox_h": o.bbox_h, "bbox_area": o.bbox_area,
            "img_w": img_w, "img_h": img_h,
        })
    return rows
