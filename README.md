# duck detector

A detector that finds Microducks in a Microduck's camera, for the robot's NPU. One class, `duck`,
320×320, INT8 RKNN. Deployed by [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

| | |
|---|---|
| dataset | [`pollen-robotics/microduck-duck-detector-dataset`](https://huggingface.co/datasets/pollen-robotics/microduck-duck-detector-dataset) |
| model | [`pollen-robotics/microduck-duck-detector`](https://huggingface.co/pollen-robotics/microduck-duck-detector) |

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
robotctl duck-detector check
sudo robotctl duck-detector update                     # or --version v4
```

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
duck path unchanged:

```bash
uv run python scripts/person_onnx.py                         # runs/detect/person/weights/best.onnx
uv run watch runs/detect/person --host 192.168.10.124        # live; --session for a sheet
# to_rknn.py as in step 5, on runs/detect/person/weights/best.onnx
```

`watch` labels boxes with the model's own class name. It gives no score for a person model,
because the corrections are of ducks. **It calls distant ducks "person"** (0.35–0.66). A duck
close to the camera is not, so filter people against the duck detector or fine-tune if that
matters.

## Hub commands

```bash
uv run dataset push [session ...]     # frames once, corrections whenever they change
uv run dataset pull [session ...]
uv run model push runs/detect/<name> [--tag <tag>]
uv run model pull [--revision <tag>]
```

## More

- [docs/pipeline.md](docs/pipeline.md) — why each stage is the way it is, and what went wrong once
- [docs/dataset.md](docs/dataset.md) — sessions, `session.json`, what to capture
