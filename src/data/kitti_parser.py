"""Parse KITTI object-detection label files into structured records.

KITTI label line = 15 space-separated fields:
  type trunc occ alpha x1 y1 x2 y2 h w l X Y Z ry
Occlusion is field index 2 (0-based): 0=visible 1=partly 2=largely 3=unknown; -1=DontCare.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List

KITTI_FIELDS = ["type", "truncation", "occlusion", "alpha",
                "x1", "y1", "x2", "y2", "h", "w", "l",
                "loc_x", "loc_y", "loc_z", "rotation_y"]


@dataclass(frozen=True)
class KittiObject:
    type: str
    truncation: float
    occlusion: int
    alpha: float
    x1: float
    y1: float
    x2: float
    y2: float
    h: float
    w: float
    l: float
    loc_x: float
    loc_y: float
    loc_z: float
    rotation_y: float

    @property
    def bbox_w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def bbox_h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def bbox_area(self) -> float:
        return self.bbox_w * self.bbox_h


def parse_label_line(line: str) -> KittiObject:
    p = line.split()
    if len(p) < 15:
        raise ValueError(f"Expected >=15 KITTI fields, got {len(p)}: {line!r}")
    return KittiObject(
        type=p[0], truncation=float(p[1]), occlusion=int(float(p[2])), alpha=float(p[3]),
        x1=float(p[4]), y1=float(p[5]), x2=float(p[6]), y2=float(p[7]),
        h=float(p[8]), w=float(p[9]), l=float(p[10]),
        loc_x=float(p[11]), loc_y=float(p[12]), loc_z=float(p[13]), rotation_y=float(p[14]),
    )


def parse_label_file(path) -> List[KittiObject]:
    objs: List[KittiObject] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            objs.append(parse_label_line(line))
    return objs
