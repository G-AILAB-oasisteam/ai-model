"""Extract pre-NMS candidates and post-NMS detections from one identical forward pass.

PRE-NMS  = decoded anchors whose class-`car` score >= cand_floor (no NMS applied).
POST-NMS = ultralytics.utils.nms.non_max_suppression over requested classes.
All boxes are rescaled to original image pixel coordinates.
"""
from __future__ import annotations
import numpy as np
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression


def extract(model, img_path, classes, car_id,
            conf_floor=0.01, nms_iou=0.7, max_det=300, cand_floor=0.01):
    t, (h, w), im0 = model.preprocess(img_path)
    raw = model.forward_raw(t).detach().to('cpu')    # (1, 4+nc, N); NMS on CPU (MPS NMS is slow)
    p = raw[0].transpose(0, 1)                       # (N, 4+nc)

    # ---- PRE-NMS car candidates (class-car channel >= cand_floor) ----
    car_scores = p[:, 4 + car_id]
    keep = car_scores >= cand_floor
    cand_xyxy = ops.xywh2xyxy(p[keep, :4])
    cand_xyxy = ops.scale_boxes((model.imgsz, model.imgsz), cand_xyxy, (h, w))
    cand_boxes = cand_xyxy.cpu().numpy()
    cand_conf = car_scores[keep].cpu().numpy()

    # ---- POST-NMS detections for requested classes ----
    post = non_max_suppression(raw, conf_floor, nms_iou, classes=classes, max_det=max_det)[0]
    post_xyxy = ops.scale_boxes((model.imgsz, model.imgsz), post[:, :4].clone(), (h, w))
    return {
        "orig_hw": (h, w),
        "cand_boxes": cand_boxes, "cand_conf": cand_conf,
        "post_boxes": post_xyxy.cpu().numpy(),
        "post_conf": post[:, 4].cpu().numpy(),
        "post_cls": post[:, 5].cpu().numpy().astype(int),
    }
