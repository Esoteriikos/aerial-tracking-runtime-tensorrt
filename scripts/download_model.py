"""Download the YOLOv8 VisDrone detector as ONNX into models/.

Source: ``EdgeFirst/visdrone-yolov8-det`` on Hugging Face, trained on
VisDrone2019-DET, 10 classes. The weights are AGPL-3.0; read that licence before
using them in a product.

    python scripts/download_model.py --variant n --size 1344x768
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "EdgeFirst/visdrone-yolov8-det"
MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="n", choices=["n", "s", "m"])
    ap.add_argument("--size", default="1344x768", choices=["1344x768", "1280", "640"])
    args = ap.parse_args()
    dest = MODELS / f"yolov8{args.variant}-visdrone-{args.size}.onnx"
    if not dest.exists():
        MODELS.mkdir(exist_ok=True)
        name = f"{args.size}/onnx/visdrone-yolov8{args.variant}-det-fp32-{args.size}.onnx"
        shutil.copyfile(hf_hub_download(REPO, name), dest)
    print(dest)


if __name__ == "__main__":
    main()
