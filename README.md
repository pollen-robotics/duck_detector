# duck detector

The detectors a Microduck runs on its NPU: one that finds other Microducks in its camera (one class,
`duck`, trained here) and one that finds people (COCO's `person`, cut out of a pretrained model —
[below](#a-person-detector-through-the-same-pipeline)). Both 320×320, INT8 RKNN, the same output
layout, run by the same code in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

| | |
|---|---|
| dataset | [`pollen-robotics/microduck-duck-detector-dataset`](https://huggingface.co/datasets/pollen-robotics/microduck-duck-detector-dataset) |
| duck model | [`pollen-robotics/microduck-duck-detector`](https://huggingface.co/pollen-robotics/microduck-duck-detector) |
| person model | [`pollen-robotics/microduck-person-detector`](https://huggingface.co/pollen-robotics/microduck-person-detector) |

## Setup

```bash
uv sync --all-extras     # the extras are not additive; always sync them all
hf auth login            # once, for the Hub
duckctl setup-code add   # once per robot: its setup code (QR label, or `robotctl system setup-code`)
```

Since daemon 0.19 a robot's camera is reachable from the LAN only through its authenticated
gateway, so `capture` and `watch` need the robot's setup code, read from where `duckctl` keeps it.
`duckctl open` working is the quick check that this laptop holds the right one.

## The whole sequence

```bash
# 1. capture a session from a duck on the same network (nothing is stopped or installed on it)
uv run capture --host 192.168.10.124 --tag kitchen-afternoon --seconds 120 --push
#    (no --host: it asks `duckctl ip` over Bluetooth; --robot <name> if you hold several codes)

# 2. correct the pre-labels in Label Studio, Ctrl-C when done; the labels go to the Hub
uv run review datasets/raw/<session> --push

# 3. one dataset from every reviewed session on the Hub, then train
uv run dataset pull
uv run dataset build                  # or --tag kitchen, --sessions a b, --exclude c
uv run train --export                 # runs/detect/duck/weights/best.{pt,onnx}

# 4. review the model through a duck's eyes before shipping it
uv run watch runs/detect/duck --host 192.168.10.124    # boxes on the live stream, in a browser
uv run watch runs/detect/duck --session               # offline: the held-out session, a sheet, P/R

# 5. quantise for the NPU, then push everything under one tag
uv run --isolated --python 3.12 --with "rknn-toolkit2==2.3.2" --with pillow --with onnxruntime \
    --with "setuptools<81" --with "onnx==1.16.1" scripts/to_rknn.py runs/detect/duck/weights/best.onnx
uv run model push runs/detect/duck --tag v4            # the next free version; needs .onnx and .rknn

# 6. on the robot: install the newest version tag, which restarts mediad onto it
robotctl detector check
sudo robotctl detector update                          # or --version v4
```

`robotctl detector` takes a name, `duck` when omitted. A daemon older than the one that knows the
person detector calls it `robotctl duck-detector`, which newer ones still accept.

**Tag with the next version number** (`v3` is current; `v2` is a September model in pixel boxes). A robot installs the newest tag that reads as a
version and skips anything else, so `duck-v2` would never be picked up unless named. `main`
follows the last push but robots don't read it. A fresh board is seeded from the pin in
microduck's `Cargo.toml` (`[workspace.metadata.detector]`), so bump that too when new boards should
ship with the new model.

## The short version of each step

- **capture** opens the same LAN WebRTC session `duckctl open` does, through the robot's
  authenticated gateway (port 9443, with the setup code), and asks the robot for `media.stream`; the robot dials a WebSocket on the laptop and pushes upright JPEG frames. Use
  `--advertise <ip>` if the laptop guesses its own address wrong; `--direct` for a robot older than
  daemon 0.19. A console open on the robot makes it busy. Many short tagged sessions beat one long one; capture rooms with no duck too.
- **review** triages, pre-labels with Grounding DINO, and opens Label Studio with the boxes drawn.
  `1` selects the label, `Ctrl+Enter` submits and advances, `Delete` removes a box. Submit empty
  frames empty.
- **dataset build** merges sessions into one YOLO dataset and holds out whole sessions, never
  frames. It refuses a single session unless `--smoke`.
- **train** fine-tunes `yolo11n` at 320 and exports ONNX.
- **watch** runs the exported model on the robot's live stream and shows the boxes at
  `localhost:8090`, or on a captured session with `--session`, writing a contact sheet under
  `datasets/predicted/` and precision/recall against the corrections. Look before you push.
- **to_rknn.py** quantises against real frames and checks the INT8 model still sees a duck; its odd
  `uv run` line is what `rknn-toolkit2` requires.

## A person detector, through the same pipeline

COCO's `yolo11n` already finds people, so there is no training: `scripts/person_onnx.py` keeps
only the person channel of the head and exports it like `train --export` would, into
`runs/detect/person`. The output is the duck model's `[1, 5, N]`, so everything after it is the
duck path unchanged — `to_rknn.py`, `watch`, `model push`, and on the robot the same decoder:

```bash
# 1. cut and export; also writes runs/detect/person/README.md, the card `model push` sends
uv run --with "onnxslim>=0.1.82" python scripts/person_onnx.py   # runs/detect/person/weights/best.{pt,onnx}

# 2. look at it through a duck's eyes
uv run watch runs/detect/person --host 192.168.10.124        # live; --session <dir> for a sheet

# 3. quantise, as step 5 above, on runs/detect/person/weights/best.onnx

# 4. publish under the person repo and its own file names
uv run model push runs/detect/person --repo pollen-robotics/microduck-person-detector \
    --stem person_detect --tag v1 --public

# 5. on the robot: not installed with the daemon, so fetch it once
sudo robotctl detector update person
```

Measured, `v1`: ~22 ms a look on the NPU, the same as the duck's; after INT8 it keeps 97% of the
float model's people across the 1,181 frames in `datasets/raw`. The robot uses it to follow people
(`[follow]` in microduck's config).

- **`onnxslim` is not in the venv**, and without it ultralytics exports without simplifying and
  says so only in a warning; hence the `--with` above.
- **`watch` labels boxes with the model's own class name**, and writes a person model's sheet beside
  the duck's (`…-person/`) rather than over it. It gives no precision/recall for a person model:
  the corrections are of ducks.
- **It calls distant ducks "person"** (0.35–0.66); a duck close to the camera it does not. On the
  robot, `[follow]` runs the duck detector alongside it and drops a person box a duck box covers.
  A fine-tune with ducks as negatives would fix it at the source.
- **The weights are Ultralytics' YOLO11, AGPL-3.0**, and the Hub card says so.

## Hub commands

```bash
uv run dataset push [session ...]     # frames once, corrections whenever they change
uv run dataset pull [session ...]
uv run model push runs/detect/<name> [--tag <tag>]
uv run model pull [--revision <tag>]
```

Both take `--repo` and `--stem` (the file names on the Hub, `<stem>.rknn` and `.onnx`) for a model
other than the duck's; they default to the duck's repo and `duck_detect`. A run with its own
`README.md` pushes that as the model card instead of the generated one.

## More

- [docs/pipeline.md](docs/pipeline.md) — why each stage is the way it is, and what went wrong once
- [docs/dataset.md](docs/dataset.md) — sessions, `session.json`, what to capture
