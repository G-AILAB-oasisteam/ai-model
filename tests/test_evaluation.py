"""Unit tests for matching, metrics, overlap and occlusion evaluation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.matching import iou_matrix, match_one_to_one
from src.evaluation.metrics import pr_curve_and_ap, prf_at_threshold
from src.evaluation.overlap_evaluation import analyze_image_pairs, bin_label
from src.evaluation.occlusion_evaluation import group_recall_stats


def test_iou_matrix():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]])[0]
    assert abs(m[0] - 1.0) < 1e-9 and m[1] == 0.0 and abs(m[2] - 1 / 3) < 1e-6


def test_matching_ignore_policy():
    r = match_one_to_one([[0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8],
                         [[0, 0, 10, 10]], [[20, 20, 30, 30]], 0.5, 0.5)
    assert list(r["pred_label"]) == ["tp", "ignore"]
    assert r["fn_gt_idx"] == [] and r["fp_idx"] == []


def test_one_to_one_no_double_match():
    # two preds on the same single GT -> one TP, one FP (not two TP)
    r = match_one_to_one([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8],
                         [[0, 0, 10, 10]], np.zeros((0, 4)), 0.5, 0.5)
    assert list(r["pred_label"]) == ["tp", "fp"]


def test_ap_perfect_and_empty():
    assert abs(pr_curve_and_ap([0.9, 0.8], [1, 1], 2)[2] - 1.0) < 1e-9
    assert np.isnan(pr_curve_and_ap([], [], 0)[2])


def test_prf_threshold():
    d = prf_at_threshold([0.9, 0.2], [1, 1], 2, 0.5)
    assert d["TP"] == 1 and d["FN"] == 1 and abs(d["recall"] - 0.5) < 1e-9


def test_overlap_merge_suspect():
    recs = analyze_image_pairs([[0, 0, 10, 10], [5, 0, 15, 10]], [0, -1], [[0, 0, 15, 10]], merge_iou=0.4)
    assert recs[0]["outcome"] == "one" and recs[0]["merge_suspect"] is True


def test_bin_label():
    assert bin_label(0.0) == "IoU=0" and bin_label(0.2) == "0.1<=IoU<0.3" and bin_label(0.9) == "IoU>=0.5"


def test_group_recall():
    gdf = pd.DataFrame({"occlusion": [0, 0, 1, 2], "detected": [True, False, True, False],
                        "matched_iou": [0.8, 0, 0.6, 0], "matched_score": [0.9, 0, 0.5, 0]})
    g = group_recall_stats(gdf).set_index("group")
    assert g.loc["Non-Occluded (L0)", "recall"] == 0.5
    assert g.loc["Largely Occluded (L2)", "recall"] == 0.0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
