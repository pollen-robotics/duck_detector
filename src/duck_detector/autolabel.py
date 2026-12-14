"""Pre-label a session with an open-vocabulary detector, for a person to correct.

Drawing the first thousand boxes by hand is the part of this that nobody does. An
open-vocabulary detector will not be right — it has never seen a Microduck — but it is right often
enough that correcting its boxes is a different job from drawing them, and it is the difference
between a dataset existing and not.

    uv sync --extra label
    uv run autolabel datasets/raw/<session> --sheet

Output is YOLO format, one `.txt` per frame beside a copy of nothing — the images stay where they
are and `images.txt` says which frame each label belongs to. Every box carries the score that
produced it in `labels.json`, because the correction pass wants to start with the confident ones
and the threshold is the first thing to argue with.

**`--sheet` renders the boxes onto a contact sheet.** Look at it before correcting anything: it is
how you find out that the prompt is describing the sofa.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from duck_detector import detectors
from duck_detector.detectors import DUCK, Profile

# Small, fast, and good at natural phrases. The alternative measured here was OWLv2, which wants
# noun phrases rather than descriptions and did worse on a robot it has never seen.
MODEL = "IDEA-Research/grounding-dino-tiny"

# **The prompt is the whole experiment, and every noun in it is a query.** Grounding DINO grounds
# each noun phrase separately, so "a small robot standing on the floor" asked it to find the floor
# as well — and it did, in a third of the frames, with a box the size of the frame. Noun phrases
# only, and nothing in them that is also furniture.
#
# The prompts themselves are in `detectors.py`, one per detector, with what each leaves out and
# why. This is the duck's, under its old name.
PROMPT = DUCK.prompt

# Two phrases mean the same duck can come back twice, once per phrase. Class-agnostic, because
# there is one class here and the phrase that found it does not matter.
NMS_IOU = 0.5

# A box bigger than this fraction of the frame is the room, not a robot. It happens when a phrase
# grounds to the whole scene, and one such box in a training set teaches the model that everything
# is a duck. Each detector has its own, with its threshold, in `detectors.py`; this is the duck's.
MAX_AREA = DUCK.max_area


def load(device: str, name: str = MODEL):
    """The detector, imported here rather than at the top of the file.

    `--help` and a dry run must work in a checkout that has only the capture dependencies, and the
    message when they are missing should be the command that fixes it rather than a traceback.
    """
    from duck_detector.torchsetup import missing

    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as error:  # pragma: no cover - depends on how the venv was synced
        raise SystemExit(missing("transformers")) from error

    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device)
    model.eval()
    return processor, model


def selected_frames(session: Path, use_all: bool) -> list[Path]:
    """The frames triage picked, or everything if asked."""
    triage = session / "triage.json"
    if use_all or not triage.exists():
        return sorted(session.glob("frame_*.jpg"))
    picked = {f["frame"] for f in json.loads(triage.read_text())["frames"] if f["select"]}
    return [f for f in sorted(session.glob("frame_*.jpg")) if f.name in picked]


def suppress(found: list[tuple[list[float], float, str]]) -> list[tuple[list[float], float, str]]:
    """Keep the best box of each cluster, and drop the ones that are really the room.

    Written out rather than pulled from torchvision: it is fifteen lines, and this package has no
    other reason to depend on it.
    """

    def area(box: list[float]) -> float:
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    def iou(a: list[float], b: list[float]) -> float:
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        overlap = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        union = area(a) + area(b) - overlap
        return overlap / union if union > 0 else 0.0

    kept: list[tuple[list[float], float, str]] = []
    for box, score, label in sorted(found, key=lambda f: -f[1]):
        if all(iou(box, other) < NMS_IOU for other, _, _ in kept):
            kept.append((box, score, label))
    return kept


def detect(
    processor,
    model,
    image: Image.Image,
    device: str,
    box_threshold: float,
    prompt: str = PROMPT,
    max_area: float = MAX_AREA,
):
    import torch

    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=0.25,
        target_sizes=[image.size[::-1]],
    )[0]
    frame_area = image.width * image.height
    found = [
        (box.tolist(), float(score), label)
        for box, score, label in zip(
            result["boxes"], result["scores"], result["text_labels"], strict=False
        )
    ]
    found = [
        (box, score, label)
        for box, score, label in found
        if (box[2] - box[0]) * (box[3] - box[1]) / frame_area <= max_area
    ]
    return suppress(found)


def to_yolo(box: list[float], width: int, height: int) -> str:
    """`class cx cy w h`, normalised — one class, so always 0."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    w, h = (x1 - x0) / width, (y1 - y0) / height
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def sheet(rows: list[tuple[Path, list]], out: Path, columns: int = 6, thumb: int = 220) -> None:
    """A contact sheet with the boxes drawn on, for looking at rather than for training."""
    cells = [(f, boxes) for f, boxes in rows]
    if not cells:
        return
    # The tile takes the frames' own shape: portrait on an alpha (720x1280), landscape on a beta
    # or DVT (1280x720). A fixed portrait tile squashes the wide camera's frames.
    with Image.open(cells[0][0]) as first:
        aspect = first.height / first.width
    width = thumb if aspect >= 1 else thumb * 3 // 2
    height = round(width * aspect)
    grid_rows = (len(cells) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, grid_rows * height), "black")
    for index, (path, boxes) in enumerate(cells):
        image = Image.open(path)
        scale_x, scale_y = width / image.width, height / image.height
        small = image.resize((width, height))
        draw = ImageDraw.Draw(small)
        for box, score, label in boxes:
            x0, y0, x1, y1 = box
            draw.rectangle(
                [x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y],
                outline="lime",
                width=2,
            )
            draw.text((x0 * scale_x + 2, y0 * scale_y + 2), f"{score:.2f} {label}", fill="lime")
        draw.text((4, 4), path.name.replace("frame_", "").replace(".jpg", ""), fill="yellow")
        canvas.paste(small, ((index % columns) * width, (index // columns) * height))
    canvas.save(out)


def run(
    session: Path,
    out: Path,
    *,
    threshold: float | None = None,
    use_all: bool = False,
    limit: int = 0,
    make_sheet: bool = False,
    detector: Profile = DUCK,
    missing_only: bool = False,
    prelabeller: str | None = None,
    redo: frozenset[str] | set[str] = frozenset(),
) -> int:
    """Pre-label a session. Returns the number of boxes drawn.

    Split out from `main` so `review` can do this itself: one command from a raw session to a
    browser ready to correct beats four commands in the right order.

    `missing_only` is for a session whose selection grew after it was pre-labelled: the frames
    already in `labels.json` keep the boxes they have, which a person may be halfway through
    correcting, and only the others are looked at. `redo` names frames to look at again all the
    same: the ones nobody has corrected, when the pre-labeller has changed since.
    """
    from duck_detector.torchsetup import prepare_cuda

    selected = selected_frames(session, use_all)
    if limit:
        selected = selected[:limit]
    out.mkdir(parents=True, exist_ok=True)

    kept: dict[str, dict] = {}
    labels_json = out / "labels.json"
    if missing_only and labels_json.exists():
        kept = {record["frame"]: record for record in json.loads(labels_json.read_text())["frames"]}
    kept = {name: record for name, record in kept.items() if name not in redo}
    frames = [path for path in selected if path.name not in kept]

    from duck_detector import prelabel

    device = prepare_cuda(mps=True)
    look, what = prelabel.build(prelabeller or detector.prelabeller, detector, device, threshold)
    print(f"{what['model']} on {device}: {len(frames)} frames, threshold {what['threshold']}")
    if detector is not DUCK:
        print(f"prompt: {detector.prompt!r}")

    drawn: dict[str, dict] = {}
    boxes_total = 0
    for path in frames:
        image = Image.open(path).convert("RGB")
        found = look(image)
        boxes_total += len(found)
        (out / f"{path.stem}.txt").write_text(
            "".join(to_yolo(box, image.width, image.height) + "\n" for box, _, _ in found)
        )
        drawn[path.name] = {
            "frame": path.name,
            "boxes": [
                {"box": box, "score": round(score, 3), "label": label}
                for box, score, label in found
            ],
        }

    # In the selection's order, the kept ones as they were.
    records = [kept.get(path.name) or drawn[path.name] for path in selected]
    rows = [
        (path, [(box["box"], box["score"], box.get("label", "")) for box in record["boxes"]])
        for path, record in zip(selected, records, strict=True)
    ]
    labels_json.write_text(
        json.dumps(
            {
                **what,
                "prompt": detector.prompt,
                "frames": records,
            },
            indent=2,
        )
        + "\n"
    )
    (out / "images.txt").write_text("".join(f"{p}\n" for p in selected))
    print(f"{boxes_total} boxes over {len(frames)} frames → {out}")

    if make_sheet:
        path = out / "sheet.png"
        sheet(rows, path)
        print(f"contact sheet → {path}")
    return boxes_total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-label a session with an open-vocabulary detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("session", type=Path)
    parser.add_argument(
        "--out", type=Path, default=None, help="default datasets/labelled/<session>"
    )
    detectors.add_argument(parser)
    parser.add_argument(
        "--threshold", type=float, default=None, help="default the detector's own: 0.30 for duck"
    )
    parser.add_argument(
        "--pre-labeller",
        choices=("dino", "agreed"),
        default=None,
        help="who draws the boxes (see prelabel.py); default the detector's own",
    )
    parser.add_argument("--all", action="store_true", help="ignore triage.json and do every frame")
    parser.add_argument("--sheet", action="store_true", help="render a contact sheet to look at")
    parser.add_argument("--limit", type=int, default=0, help="stop after N frames (a quick look)")
    args = parser.parse_args()
    detector = detectors.get(args.detector)
    detectors.check_session(args.session, detector)

    run(
        args.session,
        args.out or detector.labelled / args.session.name,
        detector=detector,
        threshold=args.threshold,
        use_all=args.all,
        limit=args.limit,
        make_sheet=args.sheet,
        prelabeller=args.pre_labeller,
    )


if __name__ == "__main__":
    main()
