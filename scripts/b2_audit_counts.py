"""Cross-check both statistical exports directly from raw labels, without model caches."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

REPORT = Path("docs/b2")
SPLITS = ("train", "val", "test")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pair_bin(a, b):
    def area(t):
        return (t[2] - t[0]) * (t[3] - t[1])
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    if not shared:
        return "IoU=0"
    iou = shared / (area(a) + area(b) - shared)
    return ("0<IoU<0.1" if iou < .1 else "0.1<=IoU<0.3" if iou < .3
            else "0.3<=IoU<0.5" if iou < .5 else "IoU>=0.5")


def count(lines):
    counts = Counter(images=1)
    boxes = []
    for line in lines:
        fields = line.split()
        if not fields or fields[0] != "Car":
            continue
        t = float(fields[1])
        level = "L" + fields[2]
        box = list(map(float, fields[4:8]))
        boxes.append(box)
        h = box[3] - box[1]
        size = "<25px" if h < 25 else "25-40px" if h < 40 else "40-70px" if h < 70 else ">=70px"
        trunc = ("T0" if t == 0 else "T0_15" if t <= .15 else "T15_30" if t <= .3
                 else "T30_50" if t <= .5 else "T50plus")
        counts.update(["Car", level, size, size + "_" + level, trunc])
        counts["smallL2"] += int(level == "L2" and h < 40)
    counts["empty"] = int(not boxes)
    counts.update(pair_bin(a, b) for a, b in combinations(boxes, 2))
    return counts


def compare(name, groups, keys):
    with (REPORT / f"{name}.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    json_rows = json.loads((REPORT / f"{name}.json").read_text())
    fields = set(csv_rows[0]) - set(keys)
    check(len(csv_rows) == len(json_rows) == len(groups), name + " row count")
    for rows in (csv_rows, json_rows):
        seen = set()
        for row in rows:
            k = tuple(row[x] for x in keys)
            check(k in groups and k not in seen, f"{name} unexpected key {k}")
            seen.add(k)
            expected = groups[k]
            check(not set(expected).difference(fields), "missing column")
            for col in fields:
                check(float(row[col]) == expected[col], f"{name} {k} {col}: {row[col]} vs {expected[col]}")
    print(name, len(groups), "rows x", len(fields), "numerical fields match CSV and JSON")


def main():
    with open("configs/b2/manifest.csv") as stream:
        frozen = list(csv.DictReader(stream))
    old = {}
    for split in SPLITS:
        for fid in Path(f"data/splits/{split}_ids.txt").read_text().split():
            check(fid not in old, "duplicate old split ID")
            old[fid] = split
    check(set(old) == {r["image_id"] for r in frozen} and len(old) == 7481, "coverage")
    drives = defaultdict(Counter)
    for row in frozen:
        fid = row["image_id"]
        raw = Path(f"data/training/label_2/{fid}.txt")
        counts = count(raw.read_text().splitlines())
        check(counts["Car"] == int(row["cars"]), "object count " + fid)
        for method, split in (("random", old[fid]), ("split", row["split"])):
            drives[method, split, row["drive"]].update(counts)
    compare("by_drive", drives, ["method", "split", "drive"])
    groups = {}
    for method in ("random", "split"):
        for split in SPLITS:
            subset = [v for k, v in drives.items() if k[:2] == (method, split)]
            total = sum(subset, Counter())
            total.update(drives=len(subset), pct=round(100 * total["images"] / len(old), 4),
                         small_drives=sum(v["smallL2"] > 0 for v in subset),
                         tiny_drives=sum(v["<25px_L2"] > 0 for v in subset),
                         top_small=max(v["smallL2"] for v in subset))
            groups[method, split] = total
    compare("comparison", groups, ["method", "split"])


if __name__ == "__main__":
    main()
