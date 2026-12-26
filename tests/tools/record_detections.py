# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "onnxruntime>=1.20", "opencv-python-headless>=4.10"]
# ///
"""Record detector output for the tracker experiments, without the runtime.

Writes the format of ``atr_track --record``. It runs the FP32 ONNX file on the
host processor, so the boxes are the detector's and ``detect_ms`` says nothing
about the runtime: replay these recordings with ``--detect-ms``. This is a test
tool, not a backend. Recordings for the GPU tables come from ``atr_track``.

    uv run --script tests/tools/record_detections.py MODEL SEQUENCE_DIR OUT.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SCORE, NMS_IOU, PAD = 0.1, 0.7, 114  # the defaults of atr::BackendOptions


def letterbox(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float, int, int]:
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = round(w * scale), round(h * scale)
    x0, y0 = round((width - nw) / 2 - 0.1), round((height - nh) / 2 - 0.1)
    canvas = np.full((height, width, 3), PAD, np.uint8)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(image, (nw, nh))
    chw = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    return chw, scale, x0, y0


def decode(out: np.ndarray, net: tuple[int, int], geometry: tuple[float, int, int], image: tuple) -> list:
    (width, height), (scale, x0, y0), (h, w) = net, geometry, image
    cls, score = out[4:].argmax(0), out[4:].max(0)
    keep = score > SCORE
    cls, score = cls[keep], score[keep]
    cx, cy, bw, bh = out[:4, keep] * np.array([width, height, width, height])[:, None]
    x1 = np.clip((cx - bw / 2 - x0) / scale, 0, w)
    y1 = np.clip((cy - bh / 2 - y0) / scale, 0, h)
    x2 = np.clip((cx + bw / 2 - x0) / scale, 0, w)
    y2 = np.clip((cy + bh / 2 - y0) / scale, 0, h)
    boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    if not len(boxes):
        return []
    kept = cv2.dnn.NMSBoxesBatched(boxes.tolist(), score.tolist(), cls.tolist(), SCORE, NMS_IOU)
    return [
        [*(round(float(v), 2) for v in boxes[j]), round(float(score[j]), 4), int(cls[j])]
        for j in np.array(kept).ravel()
        if boxes[j][2] > 0 and boxes[j][3] > 0
    ]


def main() -> None:
    model, seq, out = sys.argv[1:4]
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()[0]
    height, width = inputs.shape[2:]
    frames = sorted(Path(seq, "img1").glob("*.jpg"))
    if not frames:
        sys.exit(f"no frames in {seq}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(out, "w", encoding="utf-8") as f:
        for index, path in enumerate(frames, 1):
            image = cv2.imread(str(path))
            t0 = time.perf_counter()
            chw, *geometry = letterbox(image, width, height)
            raw = session.run(None, {inputs.name: chw})[0][0]
            # This export writes boxes as fractions of the network input.
            assert raw[0].max() <= 2, "expected normalised boxes"
            dets = decode(raw, (width, height), tuple(geometry), image.shape[:2])
            ms = round((time.perf_counter() - t0) * 1000, 2)
            f.write(json.dumps({"frame": index, "detect_ms": ms, "dets": dets}) + "\n")
            total += len(dets)
    print(f"{Path(seq).name}: {len(frames)} frames, {total} detections")


if __name__ == "__main__":
    main()
