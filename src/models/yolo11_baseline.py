"""YOLO11n baseline wrapper with an explicit, reproducible 640x640 square-letterbox path.

A single manual forward per image feeds BOTH pre-NMS candidate extraction and post-NMS
detection, guaranteeing identical preprocessing across the whole failure analysis.
"""
from __future__ import annotations
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import torch_utils


class YoloBaseline:
    def __init__(self, weights: str, imgsz: int = 640, device: str = "mps"):
        self.yolo = YOLO(weights)
        self.net = self.yolo.model.to(device).eval()
        self.device = device
        self.imgsz = imgsz
        self.letterbox = LetterBox((imgsz, imgsz), auto=False, stride=32)
        self.names = self.yolo.names

    def preprocess(self, img_path: str):
        im0 = cv2.imread(img_path)
        if im0 is None:
            raise FileNotFoundError(img_path)
        h, w = im0.shape[:2]
        im = self.letterbox(image=im0)
        t = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))  # BGR->RGB, HWC->CHW
        t = torch.from_numpy(t).float().div(255.0).unsqueeze(0).to(self.device)
        return t, (h, w), im0

    @torch.no_grad()
    def forward_raw(self, t: torch.Tensor) -> torch.Tensor:
        out = self.net(t)
        return out[0] if isinstance(out, (list, tuple)) else out  # (1, 4+nc, N)

    def model_stats(self) -> dict:
        params = torch_utils.get_num_params(self.net)
        try:
            gflops = float(torch_utils.get_flops(self.net, imgsz=self.imgsz))
        except Exception:
            gflops = float("nan")
        return {"parameters_M": params / 1e6, "parameters": params, "gflops": gflops}
