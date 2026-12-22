"""ONNX → RKNN, quantised to INT8, checked on the simulator before it ever reaches a board.

Run it with its own interpreter, because `rknn-toolkit2` publishes wheels for cp310–cp312 and this
repo runs on 3.13:

    uv run --isolated --python 3.12 --with "rknn-toolkit2==2.3.2" --with pillow \
        --with onnxruntime --with "setuptools<81" --with "onnx==1.16.1" \
        scripts/to_rknn.py runs/detect/duck-v2/weights/best.onnx

Linux only (the toolkit's wheels are manylinux). On a Mac, in a container — see docs/pipeline.md.

**Quantisation is the step where a detector that worked on a laptop stops working**, so this does
three things rather than one: builds the INT8 model, runs it on the toolkit's simulator, and reports
what it found on a frame that is known to contain a duck. A conversion that succeeds and detects
nothing is the failure worth catching here, on a desk, rather than on a robot.

The calibration images are letterboxed to the model's own input size and drawn from real sessions —
quantisation ranges come from what the camera actually produces, not from a resize of something
else.

**The boxes are quantised as fractions of the input, not pixels.** YOLO's head is one `[1, 5, N]`
tensor — cx, cy, w, h, score — and INT8 gives a tensor one scale. In pixels the box rows reach
~450, a step is ~1.8, and every score under ~0.9 rounds to zero: duck-v2 in pixels kept 2 of the 25
held-out ducks its float model found. So a copy of the ONNX with one `Mul` on the output (box rows
÷ 320, score × 1) is what gets quantised, and boxes and scores then share a 0..~1.4 range. The
robot's decoder (`duck-detect`, `box_unit`) tells the two apart by the data and scales back; the
`.onnx` pushed beside the `.rknn` stays in pixels, for ultralytics here and the CPU fallback there.

`--detector object` calibrates and checks against that detector's own sessions (`datasets/object/`)
instead of the duck's: quantisation ranges for a floor seen from above come from frames of one.
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
from pathlib import Path

from PIL import Image

# The profiles, read straight from the source tree: this runs under its own interpreter, where the
# package may not be installed, and `detectors.py` imports nothing outside the standard library.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from duck_detector import detectors  # noqa: E402

# What `mediad` will hand the model, and what `dataset build`/`train` used: RGB, letterboxed into a
# square, values 0..1. The mean/std below are how RKNN is told about that last part.
INPUT = 320
MEAN = [[0.0, 0.0, 0.0]]
STD = [[255.0, 255.0, 255.0]]

# The SoC in the robot. `rk3566` and `rk3568` share the NPU; the toolkit wants one named.
TARGET = "rk3566"

# Letterbox grey, matching ultralytics' padding so calibration sees the same borders inference will.
PAD = (114, 114, 114)


def letterbox(image: Image.Image, size: int = INPUT) -> Image.Image:
    """Scale to fit, pad to square — the same shape the training pipeline fed the model."""
    scale = min(size / image.width, size / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height))
    canvas = Image.new("RGB", (size, size), PAD)
    canvas.paste(resized, ((size - width) // 2, (size - height) // 2))
    return canvas


def calibration_set(frames: list[Path], directory: Path, count: int) -> Path:
    """Letterboxed JPEGs, and the list file RKNN reads them from."""
    random.seed(0)  # a reproducible build matters more than a fresh sample every time
    chosen = random.sample(frames, min(count, len(frames)))
    listing = directory / "calibration.txt"
    lines = []
    for index, frame in enumerate(chosen):
        path = directory / f"calib_{index:04d}.jpg"
        letterbox(Image.open(frame).convert("RGB")).save(path, quality=95)
        lines.append(str(path))
    listing.write_text("\n".join(lines) + "\n")
    sessions = len({f.parent.name for f in chosen})
    print(f"calibration: {len(chosen)} frames from {sessions} session(s)")
    return listing


Box = tuple[float, float, float, float]


def normalised(onnx_path: Path, out: Path) -> Path:
    """A copy of the model whose box rows are fractions of the input (see the module docstring).

    **No node is added: one constant is rescaled.** YOLO11's head ends `Concat(Mul(boxes, strides),
    Sigmoid(scores))`, where `strides` is a `(1, N)` constant of 8, 16 and 32 that turns grid units
    into pixels. Dividing it by the input side makes the same `Mul` produce fractions. Appending a
    `Mul` after the output instead built, and then broke the toolkit's simulator, which fed one of
    the model's own biases with garbage — so the graph's shape is left exactly as exported.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    producer = {name: node for node in graph.node for name in node.output}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    final = producer[graph.output[0].name]
    boxes = producer.get(final.input[0]) if final.op_type == "Concat" else None

    # The constant is a `Constant` node or a graph initializer depending on the onnxslim version
    # that simplified the export (duck-v2 has the node; onnxslim 0.1.99 writes an initializer).
    # Same tensor either way.
    name, tensor = None, None
    if boxes is not None and boxes.op_type == "Mul":
        for candidate in boxes.input:
            node = producer.get(candidate)
            if node is not None and node.op_type == "Constant":
                name = candidate
                tensor = next(attr for attr in node.attribute if attr.name == "value").t
                break
            if candidate in initializers:
                name, tensor = candidate, initializers[candidate]
                break
    if tensor is None:
        raise SystemExit(
            "the head does not end Concat(Mul(boxes, strides), scores) — a different export; "
            "the box rows cannot be normalised here"
        )
    users = sum(name in node.input for node in graph.node)
    if users != 1:
        raise SystemExit(f"the stride constant has {users} users; rescaling it would change them")
    array = numpy_helper.to_array(tensor).astype(np.float32) / INPUT
    tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))
    onnx.save(model, str(out))
    return out


def decode(output, threshold: float = 0.35) -> list[tuple[float, Box]]:
    """YOLO11's single-class head: `(1, 5, N)` of cx, cy, w, h, score — boxes in input pixels, or
    in fractions of the input, told apart the way the robot's `box_unit` does.

    Written here as well as in the robot's own code, because this is what says whether the quantised
    model still sees anything: a conversion that runs and finds nothing looks identical to one that
    worked, right up until the robot ignores a duck.
    """
    import numpy as np

    array = np.array(output, dtype=np.float32).reshape(5, -1).copy()
    if array[0].max() <= 4.0:  # fractions: anchor centres never pass ~1, pixels reach ~316
        array[:4] *= INPUT
    boxes = []
    for index in range(array.shape[1]):
        score = float(array[4, index])
        if score < threshold:
            continue
        cx, cy, w, h = (float(v) for v in array[:4, index])
        boxes.append((score, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    boxes.sort(key=lambda box: -box[0])

    # **Suppressed here, because the head is not.** 2100 candidates per frame means one duck comes
    # back as twenty overlapping boxes, and comparing "the best raw candidate" between two models
    # compares two arbitrary members of the same cluster. The robot will have to do this too.
    kept: list[tuple[float, tuple[float, float, float, float]]] = []
    for score, box in boxes:
        if all(iou(box, other) < 0.5 for _, other in kept):
            kept.append((score, box))
    return kept


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - overlap
    return overlap / union if union > 0 else 0.0


def arguments(argv: list[str] | None = None):
    """The command line, and the detector it names: whose frames to calibrate against and whose
    corrections to check with."""
    parser = argparse.ArgumentParser(description="Quantise a trained detector for the robot's NPU.")
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: alongside the onnx")
    parser.add_argument("--raw", type=Path, default=None, help="default: datasets/raw")
    parser.add_argument("--calibration", type=int, default=120, help="frames to quantise against")
    parser.add_argument(
        "--check",
        type=Path,
        default=None,
        help="one frame with a duck in it; by default every boxed frame of the newest session",
    )
    parser.add_argument("--reviewed", type=Path, default=None, help="default: datasets/reviewed")
    detectors.add_argument(parser)
    args = parser.parse_args(argv)
    detector = detectors.get(args.detector)
    args.raw = args.raw or detector.raw
    args.reviewed = args.reviewed or detector.reviewed
    return args, detector


def main() -> None:
    args, detector = arguments()

    if not args.onnx.exists():
        raise SystemExit(f"no {args.onnx} — `uv run train --export` writes it")
    out = args.out or args.onnx.with_suffix(".rknn")

    frames = sorted(args.raw.glob("*/frame_*.jpg"))
    if not frames:
        raise SystemExit(f"no frames under {args.raw} to calibrate against")

    from rknn.api import RKNN

    with tempfile.TemporaryDirectory() as work:
        listing = calibration_set(frames, Path(work), args.calibration)

        npu_onnx = normalised(args.onnx, Path(work) / "normalised.onnx")

        rknn = RKNN(verbose=False)
        rknn.config(mean_values=MEAN, std_values=STD, target_platform=TARGET)
        if rknn.load_onnx(model=str(npu_onnx)) != 0:
            raise SystemExit("could not load the onnx")
        print(f"building int8 for {TARGET} …")
        if rknn.build(do_quantization=True, dataset=str(listing)) != 0:
            raise SystemExit("the quantised build failed")
        if rknn.export_rknn(str(out)) != 0:
            raise SystemExit("could not write the rknn")
        print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB)")

        # The simulator, so that "it converted" and "it still works" are two separate answers.
        if rknn.init_runtime() != 0:
            print("no simulator runtime; skipping the check", file=sys.stderr)
            return
        frames_to_check = checked_frames(args)
        if not frames_to_check:
            print("no reviewed frame with a box to check against; skipping", file=sys.stderr)
            rknn.release()
            return

        import numpy as np
        import onnxruntime

        # **Every boxed frame of a session, not one.** One frame said "0 of 2 kept" about a model
        # that was fine elsewhere, and "2 of 2" about one that kept 2 ducks in 49. The float model
        # is the control: what matters is whether the ducks it finds survive quantisation.
        session = onnxruntime.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        found, kept, int8_scores = 0, 0, []
        for frame in frames_to_check:
            # An array, not a PIL image: the simulator refuses anything else.
            image = np.asarray(letterbox(Image.open(frame).convert("RGB")), dtype=np.uint8)
            quantised = decode(rknn.inference(inputs=[image[None]], data_format="nhwc")[0])
            batch = np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            float_boxes = decode(session.run(None, {session.get_inputs()[0].name: batch})[0])
            found += len(float_boxes)
            kept += matched(float_boxes, quantised)
            int8_scores += [score for score, _ in quantised]
        rknn.release()

        where = frames_to_check[0].parent.name
        print(f"\ncheck on {len(frames_to_check)} boxed frames of {where}:")
        print(f"  float onnx found {found} {detector.label}(s); int8 rknn kept {kept} of them")
        if int8_scores:
            print(f"  int8 scores {min(int8_scores):.2f}..{max(int8_scores):.2f}")
        if found and kept < 0.9 * found:
            raise SystemExit(
                f"\nquantisation lost {found - kept} of {found} detections — do not ship this .rknn"
            )


def checked_frames(args) -> list[Path]:
    """The boxed frames of one reviewed session: the one named by --check, else the newest."""
    if args.check is not None:
        return [args.check]
    for session in sorted(args.reviewed.glob("*"), reverse=True):
        frames = [
            args.raw / session.name / f"{label.stem}.jpg"
            for label in sorted(session.glob("frame_*.txt"))
            if label.read_text().strip()
        ]
        frames = [frame for frame in frames if frame.exists()]
        if frames:
            return frames
    return []


def matched(float_boxes: list, quantised: list) -> int:
    """How many float detections have an int8 one over them, matched as sets rather than best
    against best: two ducks come back in a different order from the two models."""
    remaining, count = list(quantised), 0
    for _, box in float_boxes:
        overlaps = [iou(box, other) for _, other in remaining]
        if overlaps and max(overlaps) >= 0.5:
            remaining.pop(overlaps.index(max(overlaps)))
            count += 1
    return count


if __name__ == "__main__":
    main()
