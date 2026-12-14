"""The pre-labellers: who draws the first boxes a person then corrects.

Two, picked per detector (`prelabeller` in `detectors.py`) or with `--pre-labeller`:

* **`dino`**: Grounding DINO tiny asked for the detector's prompt. What the duck was built with,
  and still the duck's.
* **`agreed`**: a box is drawn only where two different models both see something. One proposes,
  generously; the other only has to have a box in the same place, however unsure. Each alone
  invents plenty, but they invent different things, and a real object is where they agree.

  - With a trained model of this detector on disk: OWLv2 proposes and that model confirms.
    **Every session reviewed and trained on makes the next session's pre-labels better.** The
    model is `runs/detect/<run>-assist` if there is one, else the detector's own
    `runs/detect/<run>`, so `uv run dataset build` and `uv run train` again is retraining enough;
    `--name <run>-assist` on `train` keeps a model for this job apart from the one for robots.
  - Without one (the first session of a new detector): Grounding DINO base proposes and OWLv2
    confirms.

Measured against the corrections of three object sessions with `scripts/prelabel_bench.py`, as
boxes to delete, add or fix per 100 frames, each model only on sessions it had not seen:

    dino (tiny, 0.25)                       244, 191, 232    0.75 s a frame
    Grounding DINO base alone, 0.30         138, 120, 110    1.05
    OWLv2 alone, 0.25                       112, 129, 102    0.38
    the trained model alone, 0.6             25,   –, 116    0.02   (its own room; a new room)
    agreed, no model (DINO base ∩ OWLv2)     81,  75,  58    1.45
    agreed, with the model (OWLv2 ∩ model)   30,   –,  36    0.40

(The two living-room sessions, then an office. The middle one has no number for the model: the
only model that had not seen it was trained on too little to be worth a line.)

The trained model alone is the best there is in a room it has seen and no better than OWLv2 in one
it has not; agreed with OWLv2 it is good in both, which is why that is the default rather than the
model alone.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from duck_detector import autolabel
from duck_detector.detectors import Profile

NAMES = ("dino", "agreed")

DINO_BASE = "IDEA-Research/grounding-dino-base"
OWL = "google/owlv2-base-patch16-ensemble"

# The proposer's threshold is the one that decides how many boxes there are; the confirmer's is
# low on purpose, since all it is asked is whether it saw anything there at all.
OWL_PROPOSES = 0.15
DINO_PROPOSES = 0.25
OWL_CONFIRMS = 0.15
MODEL_CONFIRMS = 0.05

# Two boxes are of the same thing from this overlap up.
SAME = 0.5

Found = list[tuple[list[float], float, str]]


def iou(a: list[float], b: list[float]) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def agree(proposed: Found, confirmed: Found) -> Found:
    """The proposed boxes that the other model also has a box on."""
    return [
        found for found in proposed if any(iou(found[0], other[0]) >= SAME for other in confirmed)
    ]


def small(found: Found, image: Image.Image, max_area: float) -> Found:
    limit = max_area * image.width * image.height
    return [f for f in found if (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]) <= limit]


# ── the models, each as `look(image) → boxes` ────────────────────────────────


def grounding_dino(device: str, prompt: str, threshold: float, name: str = DINO_BASE):
    processor, model = autolabel.load(device, name)

    def look(image: Image.Image) -> Found:
        return autolabel.detect(processor, model, image, device, threshold, prompt, max_area=1.0)

    return look


def owlv2(device: str, prompt: str, threshold: float, name: str = OWL):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()
    # Its queries are a list where Grounding DINO's are one sentence: the same phrases.
    queries = [phrase.strip() for phrase in prompt.split(".") if phrase.strip()]

    def look(image: Image.Image) -> Found:
        inputs = processor(text=[queries], images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # OWLv2 pads the picture to a square before it looks, and its boxes are of that square.
        side = max(image.size)
        result = processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=[(side, side)]
        )[0]
        found = [
            (box.tolist(), float(score), queries[int(label)])
            for box, score, label in zip(
                result["boxes"], result["scores"], result["labels"], strict=True
            )
        ]
        return autolabel.suppress(found)

    return look


def trained(weights: Path, threshold: float, imgsz: int = 320, label: str = "model"):
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def look(image: Image.Image) -> Found:
        result = model.predict(image, imgsz=imgsz, conf=threshold, verbose=False)[0]
        return [
            (box.tolist(), float(score), label)
            for box, score in zip(result.boxes.xyxy, result.boxes.conf, strict=True)
        ]

    return look


def own_model(detector: Profile) -> Path | None:
    """The trained weights that confirm this detector's pre-labels, if there are any here.

    `runs/detect/<run>-assist` first: a model trained for this job alone, on every reviewed
    session, where the detector's own run holds the newest back to be scored on. Then
    `runs/detect/<run>`. Each under the working directory, then under wherever ultralytics is
    set to write runs: that is not always here (a git worktree trains into the main checkout's).
    """
    roots = [Path("runs")]
    try:
        from ultralytics import settings

        roots.append(Path(settings["runs_dir"]))
    except Exception:  # noqa: BLE001 - no ultralytics, no second place to look
        pass
    for run in (f"{detector.run}-assist", detector.run):
        for root in roots:
            weights = root / "detect" / run / "weights" / "best.pt"
            if weights.exists():
                return weights
    return None


# ── the pre-labellers ────────────────────────────────────────────────────────


def build(name: str, detector: Profile, device: str, threshold: float | None = None):
    """`(look, what)`: the pre-labeller called `name` for this detector, and a description of it
    for `labels.json`. `threshold` overrides the proposer's."""
    if name == "dino":
        threshold = detector.threshold if threshold is None else threshold
        processor, model = autolabel.load(device)

        def look(image: Image.Image) -> Found:
            return autolabel.detect(
                processor, model, image, device, threshold, detector.prompt, detector.max_area
            )

        return look, {"model": autolabel.MODEL, "threshold": threshold}

    if name != "agreed":
        raise SystemExit(f"no pre-labeller called {name!r}; there is {', '.join(NAMES)}")

    weights = own_model(detector)
    if weights is not None:
        threshold = OWL_PROPOSES if threshold is None else threshold
        proposes = owlv2(device, detector.prompt, threshold)
        confirms = trained(weights, MODEL_CONFIRMS, label=detector.label)
        what = {"model": f"{OWL} agreed with {weights}", "threshold": threshold}
    else:
        threshold = DINO_PROPOSES if threshold is None else threshold
        proposes = grounding_dino(device, detector.prompt, threshold)
        confirms = owlv2(device, detector.prompt, OWL_CONFIRMS)
        what = {"model": f"{DINO_BASE} agreed with {OWL}", "threshold": threshold}

    def look(image: Image.Image) -> Found:
        return agree(small(proposes(image), image, detector.max_area), confirms(image))

    return look, what
