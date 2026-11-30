"""COCO yolo11n, cut down to its `person` class, exported the way `train --export` exports a duck.

    uv run python scripts/person_onnx.py                 # runs/detect/person/weights/best.onnx
    uv run python scripts/person_onnx.py --imgsz 256

No training: COCO already knows people. The head's class branch ends, at each of its three scales,
in a 1×1 conv with 80 output channels; keeping only channel 0 (person) makes the head emit
`[1, 5, N]` — cx, cy, w, h, score — exactly the duck model's layout. So `scripts/to_rknn.py` and
the robot's `duck-detect` decoder take it unchanged, and the slicing costs nothing in accuracy: the
other 79 channels never fed the person score.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

PERSON = 0  # COCO class index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--out", type=Path, default=Path("runs/detect/person/weights"))
    args = parser.parse_args()

    yolo = YOLO(args.weights)
    net = yolo.model
    head = net.model[-1]
    if head.nc != 80:
        raise SystemExit(f"expected a COCO head (80 classes), got {head.nc}")

    for branch in head.cv3:
        conv = branch[-1]
        if not isinstance(conv, torch.nn.Conv2d) or conv.out_channels != head.nc:
            raise SystemExit(f"unexpected class-branch tail {conv}")
        sliced = torch.nn.Conv2d(conv.in_channels, 1, conv.kernel_size, conv.stride, bias=True)
        with torch.no_grad():
            sliced.weight.copy_(conv.weight[PERSON : PERSON + 1])
            sliced.bias.copy_(conv.bias[PERSON : PERSON + 1])
        branch[-1] = sliced

    head.nc = 1
    head.no = head.nc + head.reg_max * 4
    net.nc = 1
    net.names = {0: "person"}
    net.yaml["nc"] = 1

    args.out.mkdir(parents=True, exist_ok=True)
    pt = args.out / "best.pt"
    yolo.save(str(pt))

    # Same flags as `train --export`: static shapes, opset 12, simplified, no NMS in the graph.
    path = YOLO(str(pt)).export(
        format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False, nms=False
    )
    onnx = args.out / "best.onnx"
    if Path(path) != onnx:
        shutil.move(path, onnx)
    print(f"onnx → {onnx}")
    # The Hub card, which `model push` takes from the run rather than generating a duck's.
    (args.out.parent / "README.md").write_text(CARD.format(imgsz=args.imgsz))


CARD = """---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
  - robotics
  - microduck
  - yolo
  - rknn
---

# Microduck person detector

Finds people in a Microduck's camera. Ultralytics' COCO-pretrained `yolo11n`, **not retrained**:
the head's class branch is cut to its `person` channel, so the output is `[1, 5, N]` (cx, cy, w, h,
score) — the duck detector's layout — and the robot runs it with the same code. {imgsz}×{imgsz}
letterboxed RGB input. Made by `scripts/person_onnx.py` in
[pollen-robotics/duck_detector](https://github.com/pollen-robotics/duck_detector) and run on the
robot by `duck-detect` in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

`person_detect.rknn` is INT8 for the RK3566's NPU, quantised against frames from a Microduck's
camera; on the simulator it keeps 97% of the float model's people. `.onnx` is the float model
(static shapes, opset 12), `.pt` the cut-down checkpoint. ~22 ms a look on the NPU.

**It calls distant Microducks "person"** (0.35–0.66): a walking duck is humanoid enough for COCO.
Close ones it does not. A consumer that also runs the duck detector should prefer the duck.

The weights are Ultralytics' YOLO11, under AGPL-3.0.
"""


if __name__ == "__main__":
    main()
