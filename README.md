# duck detector

The detectors a Microduck runs on its NPU: one that finds other Microducks in its camera (one class,
`duck`, trained here) and one that finds people (COCO's `person`, cut out of a pretrained model —
[below](#a-person-detector-through-the-same-pipeline)). Both 320×320, INT8 RKNN, the same output
layout, run by the same code in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).
A third, `object` — small things on the floor the robot can pick up — is set up to be trained the
same way and has no data yet ([below](#an-object-detector-through-the-same-pipeline)).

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

## An object detector, through the same pipeline

Small things lying on the floor that the robot can pick up with its beak: first a known few (an
orange bottle cap, a pen), later anything small. One class, `object`. It feeds a grasp policy that
wants the object's place on the floor to about 2 cm at 15–60 cm, so a tight box on a small thing
seen from above matters more than finding one across the room.

Every command is the duck's with `--detector object`, which picks the class, the pre-labeller's
prompt, the folders and the repos (`src/duck_detector/detectors.py`). Its sessions live in
`datasets/object/`, never among the duck's:

```bash
# 1. capture, from a production-equivalent robot (beta/DVT, the 85° camera); many short sessions
uv run capture --detector object --host 192.168.10.124 --tag desk-cap-pen --seconds 120
#    → datasets/object/raw/<session>; --push also sends it (the first push creates the dataset repo)

# 2. correct the pre-labels; look at datasets/object/labelled/<session>/sheet.png first
uv run review datasets/object/raw/<session> --detector object        # --push to send the labels

# 3. one dataset from every reviewed object session, then train
uv run dataset pull --detector object      # once the sessions are on the Hub
uv run dataset build --detector object     # datasets/object/yolo, names: {0: object}
uv run train --detector object --export    # runs/detect/object/weights/best.{pt,onnx}

# 4. look before shipping; precision/recall against the object corrections
uv run watch runs/detect/object --host 192.168.10.124
uv run watch runs/detect/object --session

# 5. quantise against object frames, then push under the object repo and its file names
uv run --isolated --python 3.12 --with "rknn-toolkit2==2.3.2" --with pillow --with onnxruntime \
    --with "setuptools<81" --with "onnx==1.16.1" scripts/to_rknn.py \
    runs/detect/object/weights/best.onnx --detector object
uv run model push runs/detect/object --detector object --tag v1

# 6. on the robot
sudo robotctl detector update object
```

- **Step 6 needs the robot to know a detector called `object`**: an entry of that name in
  [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck), as `person` has,
  pointing at the repo `pollen-robotics/microduck-object-detector` and the files
  `object_detect.{rknn,onnx}` (the robot derives the stem from the name). Not written yet, and not
  this repo's to write: until it exists the model can be pushed but not installed. The robot also
  has to be able to read the model repo; the person's was pushed `--public`.
- **Neither Hub repo exists yet.** `pollen-robotics/microduck-object-detector-dataset` and
  `pollen-robotics/microduck-object-detector` are defaults in code, created private by the first
  `dataset push` / `model push` (`OBJECT_DATASET_REPO` and `OBJECT_MODEL_REPO` override them).
- **A session knows its detector** (`"detector": "object"` in `session.json`; a duck's has no such
  field). `review`, `dataset build` and `dataset push` refuse a session that sits in the other
  detector's tree or is named without the right `--detector`, so a duck is never labelled `object`.
- **Its pre-labeller is `agreed`, not the duck's `dino`**: a box is drawn only where two models
  both see something (`prelabel.py`, with the measurements). Once an object model has been
  trained here (`runs/detect/object`), OWLv2 proposes and that model confirms; before, Grounding
  DINO base proposes and OWLv2 confirms. Against the corrections of the first three sessions it
  leaves about a quarter of the boxes to delete, add or fix that `dino` did (36 per 100 frames
  against 232 in a room the model had never seen; 58 to 81 against 191 to 244 with no model at
  all).
  **It gets better as sessions accumulate, and retraining it is step 3 above**: after a
  session is reviewed, `uv run dataset build --detector object` and `uv run train --detector
  object` again, and the next `review` uses the new model. `--name object-assist` on that
  `train` keeps the pre-labeller's model apart from the one for robots, and is used first. `--pre-labeller dino` on `review` or
  `autolabel` asks for the old one. `scripts/prelabel_bench.py` scores any other candidate.
- **The prompt** is `"a bottle cap. a pen. a small object. a lego brick. a toy brick. a small
  toy."`, in `detectors.py`, with the box-size cap (10 % of the frame). Both pre-labellers use
  it. A kind of object the pre-labeller misses is usually a phrase missing here.
- **A changed pre-labeller redraws what nobody has corrected**: when the prompt, the trained
  model or the rule is not the one a session's boxes were drawn with, the next `review` of it
  draws them again on the frames with no reviewed label and replaces those tasks in the Label
  Studio project. A corrected frame is never touched.
- **Review shows every frame of an object session**, where a duck's is triaged to fifty. Triage
  keeps the sharpest, busiest frames: shelves and furniture, and a robot standing still sends the
  same one twenty times. What it drops is the blurred frames and the bare floor with a cap on it,
  which are the ones this detector is for. The counts are the profile's (`triage_want`,
  `triage_negatives` in `detectors.py`). Skip in Label Studio what cannot be labelled: a skipped
  frame is left out of the dataset, an empty one submitted is a negative.
- **A review can be picked up again.** Running `review` on a session whose selection has grown
  (one triaged to fifty before the above) pre-labels the frames that have no boxes yet and adds
  them to the session's Label Studio project. The frames already there, corrected or not, are
  not touched.
- **`watch` follows the model's class**: an `object` model is scored against the object
  corrections with nothing more said; `--detector` overrides.

## Hub commands

```bash
uv run dataset push [session ...]     # frames once, corrections whenever they change
uv run dataset pull [session ...]
uv run model push runs/detect/<name> [--tag <tag>]
uv run model pull [--revision <tag>]
```

All four take `--detector` (`duck` when omitted), which picks the repo and the file names. The
`model` commands also take `--repo` and `--stem` (the file names on the Hub, `<stem>.rknn` and
`.onnx`) for a model with no profile here, the person's; they default to the detector's. A run with its own
`README.md` pushes that as the model card instead of the generated one.

## More

- [docs/pipeline.md](docs/pipeline.md) — why each stage is the way it is, and what went wrong once
- [docs/dataset.md](docs/dataset.md) — sessions, `session.json`, what to capture
