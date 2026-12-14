"""Which pre-labeller leaves a person the least to do, measured against what they corrected.

    B="uv run python scripts/prelabel_bench.py"
    $B predict IDEA-Research/grounding-dino-tiny --key gdino-tiny          # slow, cached
    $B predict yolo --weights runs/detect/object/weights/best.pt --key v1 \\
        --sessions 20261214T094042Z_office-daylight_Prod-Surfphit
    $B table "dino = gdino-tiny@0.25,area=0.1" "v1 = v1@0.3" "both = v1@0.3 + gdino-tiny@0.3"

`predict` runs one model over the reviewed frames of each session at a very low threshold and
keeps every box, in `datasets/<detector>/bench/<key>/<session>.json`. `table` then scores any
threshold, filter or combination of those without running a model again: precision, recall and
clicks (`agreement.clicks`: boxes to delete, to add and to fix) per 100 frames.

**A model is only scored on sessions it was not trained on**: say which with `--sessions`.

The corrections were made by editing Grounding DINO tiny's boxes, so a box of its that was left
alone matches exactly, where another model's equally good box matches at 0.8. At IoU 0.5 that is
a small bias in its favour, and it is in its favour.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from duck_detector import agreement, detectors, prelabel  # noqa: E402

LOW = 0.10  # every box above this is kept; thresholds are compared afterwards


def reviewed_frames(detector, session: str) -> list[Path]:
    labels = sorted((detector.reviewed / session).glob("frame_*.txt"))
    return [detector.raw / session / f"{label.stem}.jpg" for label in labels]


def sessions_of(detector) -> list[str]:
    return sorted(p.name for p in detector.reviewed.iterdir() if any(p.glob("frame_*.txt")))


# ── the models ───────────────────────────────────────────────────────────────


def looker(args, detector):
    """`look(image) → boxes` for what `predict` was asked for: a pre-labeller as `review` would
    run it, or one model alone with every box above `LOW` kept."""
    from duck_detector.torchsetup import prepare_cuda

    device = prepare_cuda(mps=True)
    prompt = args.prompt or detector.prompt
    if args.model in prelabel.NAMES:
        look, what = prelabel.build(args.model, detector, device)
        print(what["model"])
        return look
    if args.model == "yolo":
        return prelabel.trained(Path(args.weights), 0.05, args.imgsz)
    if "owl" in args.model:
        return prelabel.owlv2(device, prompt, LOW, args.model)
    return prelabel.grounding_dino(device, prompt, LOW, args.model)


def predict(args, detector) -> None:
    look = looker(args, detector)
    for session in args.sessions or sessions_of(detector):
        out = detector.root / "bench" / args.key / f"{session}.json"
        if out.exists() and not args.again:
            continue
        frames = reviewed_frames(detector, session)[:: args.step]
        look(Image.open(frames[0]).convert("RGB"))  # the first look pays for the warm-up
        start, found = time.perf_counter(), {}
        for path in frames:
            image = Image.open(path).convert("RGB")
            found[path.name] = [
                {"box": [round(v, 1) for v in box], "score": round(score, 3)}
                for box, score, _ in look(image)
            ]
        seconds = (time.perf_counter() - start) / len(frames)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"seconds": round(seconds, 3), "frames": found}))
        print(
            f"{args.key}  {session[:28]}  {len(frames)} frames  {seconds:.2f} s/frame", flush=True
        )


# ── scoring ──────────────────────────────────────────────────────────────────


def load(detector, key: str, session: str) -> dict | None:
    path = detector.root / "bench" / key / f"{session}.json"
    return json.loads(path.read_text()) if path.exists() else None


def area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def keep(boxes: list, threshold: float, max_area: float, size, top: float = 0.0) -> list:
    """The boxes over `threshold`, not bigger than `max_area` of the frame, and not wholly in the
    top `top` of it (a crude horizon: what the robot can pick up is on the floor, below it)."""
    width, height = size
    return [
        b
        for b in boxes
        if b["score"] >= threshold
        and area(b["box"]) <= max_area * width * height
        and b["box"][3] >= top * height
    ]


def merged(first: list, second: list, how: str) -> list:
    """`union`: everything, the second's boxes dropped where the first already has one.
    `both`: the first's boxes that the second also found."""
    near = lambda box, others: any(agreement.iou(box["box"], o["box"]) >= 0.5 for o in others)  # noqa: E731
    if how == "union":
        return first + [b for b in second if not near(b, first)]
    return [b for b in first if near(b, second)]


def score(detector, session: str, boxes_of) -> dict | None:
    """`boxes_of(frame name, size)` → the candidate's boxes; summed over the reviewed frames."""
    total = {"accepted": 0, "fixed": 0, "added": 0, "deleted": 0, "frames": 0}
    for path in reviewed_frames(detector, session):
        size = Image.open(path).size
        guesses = boxes_of(path.name, size)
        if guesses is None:
            continue
        label = detector.reviewed / session / f"{path.stem}.txt"
        truth = [
            tuple(v * s for v, s in zip(agreement.yolo_to_xyxy(line), size * 2, strict=True))
            for line in label.read_text().splitlines()
            if line.strip()
        ]
        for name, count in agreement.clicks(truth, [tuple(g["box"]) for g in guesses]).items():
            total[name] += count
        total["frames"] += 1
    return total if total["frames"] else None


def row(name: str, total: dict, seconds: float | None) -> str:
    drawn = total["accepted"] + total["fixed"] + total["deleted"]
    real = total["accepted"] + total["fixed"] + total["added"]
    work = total["fixed"] + total["added"] + total["deleted"]
    per = 100 / total["frames"]
    return (
        f"{name:<46} {total['frames']:>4} {total['accepted'] / max(drawn, 1):>5.0%} "
        f"{total['accepted'] / max(real, 1):>5.0%} {work * per:>7.0f} "
        f"{total['deleted'] * per:>5.0f} {total['added'] * per:>5.0f} {total['fixed'] * per:>5.0f} "
        f"{'' if seconds is None else f'{seconds:>6.2f}'}"
    )


HEADER = (
    f"{'candidate':<46} {'frm':>4} {'prec':>5} {'rec':>5} {'clk/100':>7} "
    f"{'del':>5} {'add':>5} {'fix':>5} {'s/frm':>6}"
)


def table(args, detector) -> None:
    """Each line of `--rows` is `name = key@threshold[,area=0.1][,top=0.2] [+|& key@threshold…]`."""
    for session in args.sessions or sessions_of(detector):
        print(f"\n{session}\n{HEADER}")
        for line in args.rows:
            name, _, spec = (part.strip() for part in line.partition("="))
            parts, how = [], "union"
            for token in spec.replace("&", " & ").replace("+", " + ").split():
                if token in "+&":
                    how = "union" if token == "+" else "both"
                    continue
                key, _, rest = token.partition("@")
                options = rest.split(",")
                extra = dict(o.split("=") for o in options[1:])
                parts.append(
                    (
                        key,
                        float(options[0]),
                        float(extra.get("area", 1)),
                        float(extra.get("top", 0)),
                        float(extra.get("sure", 9)),
                    )
                )
            loaded = [load(detector, key, session) for key, *_ in parts]
            if any(found is None for found in loaded):
                continue

            def boxes_of(frame, size, parts=parts, loaded=loaded, how=how):
                if any(frame not in found["frames"] for found in loaded):
                    return None
                kept = [
                    keep(found["frames"][frame], threshold, max_area, size, top)
                    for found, (_, threshold, max_area, top, _) in zip(loaded, parts, strict=True)
                ]
                out = kept[0]
                for other in kept[1:]:
                    out = merged(out, other, how)
                # `sure=T` on the first: its boxes from T up are kept whatever the others say.
                sure = [box for box in kept[0] if box["score"] >= parts[0][4] and box not in out]
                return out + sure

            total = score(detector, session, boxes_of)
            if total:
                print(row(name, total, sum(found["seconds"] for found in loaded)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--detector", choices=sorted(detectors.PROFILES), default="object")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("predict")
    p.add_argument(
        "model",
        help="a Hub model id (Grounding DINO or OWLv2), `yolo`, or a pre-labeller: dino, agreed",
    )
    p.add_argument("--key", required=True, help="what to call these predictions")
    p.add_argument("--prompt", default=None, help="default: the detector's")
    p.add_argument("--weights", default=None, help="for yolo")
    p.add_argument("--imgsz", type=int, default=320, help="for yolo")
    p.add_argument("--sessions", nargs="*", default=None, help="default: every reviewed one")
    p.add_argument("--step", type=int, default=1, help="every Nth reviewed frame")
    p.add_argument("--again", action="store_true")
    t = commands.add_parser("table")
    t.add_argument("rows", nargs="+")
    t.add_argument("--sessions", nargs="*", default=None)
    args = parser.parse_args()
    detector = detectors.get(args.detector)
    {"predict": predict, "table": table}[args.command](args, detector)


if __name__ == "__main__":
    main()
