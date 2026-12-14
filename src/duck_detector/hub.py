"""The Hugging Face Hub as the place the data and the models live.

The repository carries the recipe; the Hub carries the rest, in two repos:

* **the dataset** `pollen-robotics/microduck-duck-detector-dataset` — `raw/<session>/` frames and
  `session.json`, `labelled/<session>/` the pre-labeller's boxes, `reviewed/<session>/` what a
  person corrected. The tree is `datasets/` here, minus the two directories that are scratch
  (`review/`, Label Studio's tasks, and `yolo/`, what `dataset build` assembles from the rest).
* **the model** `pollen-robotics/microduck-duck-detector` — `duck_detect.pt`, `.onnx` and `.rknn`
  at the root under fixed names, with one git tag per training run (`v2`, …). A robot installs a
  tag, not `main`: `robotctl duck-detector update` takes the newest tag that reads as a version
  number (`v2`, `2.1`), and ignores any other unless named with `--version`. It wants both the
  `.rknn` and the `.onnx` under that tag. The run's `summary.json`, `results.csv` and `args.yaml`
  ride along so a number in the model card can be traced to the run that produced it.

Sessions are pushed whole and never rewritten: a frame that reached the Hub is a frame somebody
may have labelled, and labels name frames by file. Corrections are the one thing that changes, and
they change by session, so `reviewed/<session>/` is replaced as a unit.

`DUCK_DATASET_REPO` and `DUCK_MODEL_REPO` override the repo names, for a fork or a scratch account.

Everything above is the duck's. Another detector (`detectors.py`) has the same two repos under its
own name and the same layout inside them, and every function here takes the profile to work on;
without one it is the duck's, as it always was.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from duck_detector import detectors
from duck_detector.detectors import DUCK, Profile

# The duck's, kept under their old names for whoever imports them.
DATASET_REPO = DUCK.dataset_repo
MODEL_REPO = DUCK.model_repo

DATASETS = DUCK.root
# What of `datasets/` is data rather than scratch, in the order it is produced.
KINDS = ("raw", "labelled", "reviewed")

WEIGHTS = Path("weights")
# The names on the Hub, and what the robot downloads: `<stem>.rknn` and `<stem>.onnx`. The robot
# derives the stem from the detector's name (`duck` → `duck_detect`), so another detector pushed
# from here (`scripts/person_onnx.py`) passes `--stem person_detect` with its own `--repo`.
MODEL_STEM = DUCK.stem
MODEL_FILES = ("best.pt", "best.onnx", "best.rknn")
RUN_FILES = ("summary.json", "build.json", "results.csv", "args.yaml")
# Derived, for looking at rather than for training, and never pushed: the Hub's dataset viewer
# guesses an image-folder layout from whatever pictures it finds, and three contact sheets labelled
# by directory name made it show three rows and none of the frames. `autolabel --sheet` remakes one.
SCRATCH_FILES = ("sheet.png",)


def api():
    from huggingface_hub import HfApi

    return HfApi()


def ensure_repo(repo: str, repo_type: str, *, private: bool) -> None:
    """Create the repo if it is not there. Private unless asked: frames of somebody's room."""
    api().create_repo(repo, repo_type=repo_type, private=private, exist_ok=True)


# ── sessions ─────────────────────────────────────────────────────────────────


def local_sessions(root: Path = DATASETS) -> list[str]:
    return sorted(p.name for p in (root / "raw").glob("*") if (p / "session.json").exists())


def hub_files(repo: str = DATASET_REPO) -> set[str]:
    """Every path the dataset repo holds — so a push sends what is missing and nothing twice."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        return set(api().list_repo_files(repo, repo_type="dataset"))
    except RepositoryNotFoundError:
        return set()


def sessions_of(files: set[str], kind: str) -> set[str]:
    return {
        path.split("/")[1] for path in files if path.startswith(f"{kind}/") and path.count("/") >= 2
    }


def session_record(session: str, root: Path = DATASETS) -> dict[str, Any]:
    path = root / "raw" / session / "session.json"
    return json.loads(path.read_text()) if path.exists() else {"session": session}


def push_sessions(
    sessions: list[str] | None = None,
    *,
    detector: Profile = DUCK,
    repo: str | None = None,
    root: Path | None = None,
    private: bool = True,
    force: bool = False,
) -> list[str]:
    """Upload sessions — every kind that exists locally — in one commit per session.

    Frames already on the Hub are not sent again (`force` sends them anyway); corrections are, so
    re-running after a review updates the labels and nothing else.
    """
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    repo = repo or detector.dataset_repo
    root = root or detector.root
    wanted = sessions or local_sessions(root)
    if not wanted:
        raise SystemExit(f"no sessions under {root / 'raw'}")
    # Before anything is created or sent: one detector's session in another's repo is a mistake
    # that every later pull would copy onto somebody else's disk.
    for session in wanted:
        if (root / "raw" / session).is_dir():
            detectors.check_session(root / "raw" / session, detector)
    ensure_repo(repo, "dataset", private=private)
    on_hub = hub_files(repo)
    hf = api()

    pushed = []
    for session in wanted:
        operations: list[Any] = []
        parts = []
        for kind in KINDS:
            directory = root / kind / session
            if not directory.is_dir():
                continue
            # Frames are immutable once pushed; labels are replaced whole, which is an upload of
            # what is local plus a delete of whatever the Hub has that is not local any more.
            if kind == "raw" and session in sessions_of(on_hub, "raw") and not force:
                continue
            prefix = f"{kind}/{session}/"
            local = {
                prefix + path.relative_to(directory).as_posix(): path
                for path in directory.rglob("*")
                if path.is_file() and path.name not in SCRATCH_FILES
            }
            for stale in sorted(p for p in on_hub if p.startswith(prefix) and p not in local):
                operations.append(CommitOperationDelete(path_in_repo=stale))
            for in_repo, path in sorted(local.items()):
                operations.append(
                    CommitOperationAdd(path_in_repo=in_repo, path_or_fileobj=str(path))
                )
            parts.append(f"{kind} ({len(local)} files)")
        if not operations:
            print(f"   {session}: already on the Hub", file=sys.stderr)
            continue
        message = f"{session}: {', '.join(parts)}"
        print(f"== pushing {message}", file=sys.stderr)
        hf.create_commit(repo, repo_type="dataset", operations=operations, commit_message=message)
        pushed.append(session)

    # The card last, from everything now local — after a pull, that is everything there is.
    hf.upload_file(
        path_or_fileobj=dataset_card(root, repo, detector).encode(),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
        commit_message="dataset card",
    )
    print(f"== https://huggingface.co/datasets/{repo}", file=sys.stderr)
    return pushed


def pull_sessions(
    sessions: list[str] | None = None,
    *,
    detector: Profile = DUCK,
    repo: str | None = None,
    root: Path | None = None,
) -> Path:
    """Bring sessions down into `datasets/`, in the same layout, only what is missing or changed."""
    from huggingface_hub import snapshot_download

    repo = repo or detector.dataset_repo
    root = root or detector.root

    patterns = (
        [f"{kind}/{session}/*" for session in sessions for kind in KINDS]
        if sessions
        else [f"{kind}/*" for kind in KINDS]
    )
    path = snapshot_download(
        repo, repo_type="dataset", local_dir=str(root), allow_patterns=patterns
    )
    print(f"== {len(local_sessions(root))} sessions in {root}", file=sys.stderr)
    return Path(path)


def dataset_card(root: Path, repo: str, detector: Profile = DUCK) -> str:
    """A README for the dataset repo, with the sessions table regenerated from `session.json`."""
    rows = []
    for session in local_sessions(root):
        record = session_record(session, root)
        labelled = (root / "reviewed" / session).is_dir()
        rows.append(
            f"| `{session}` | {record.get('tag', '')} | {record.get('robot', '')} | "
            f"{record.get('frames', '')} | {record.get('hz', '')} | "
            f"{'yes' if labelled else ''} | {record.get('note', '')} |"
        )
    table = "\n".join(rows) if rows else "| — | | | | | | |"
    label = detector.label
    pull = f"uv run dataset pull{detector.flag} ".ljust(29)
    push = f"uv run dataset push{detector.flag} ".ljust(29)
    return f"""---
license: apache-2.0
task_categories:
  - object-detection
tags:
  - robotics
  - microduck
pretty_name: Microduck {detector.name} detector
configs:
  - config_name: frames
    data_files:
      - split: train
        path: raw/*/frame_*.jpg
---

# {detector.heading}

Frames from a Microduck's own camera — a wide lens 20 cm off the floor, turned upright by the
robot before anything sees it — with bounding boxes on {detector.boxes_on}. One class,
`{detector.label}`. Captured, labelled and trained with
[pollen-robotics/duck_detector](https://github.com/pollen-robotics/duck_detector); the model that
comes out of it is [`{detector.model_repo}`](https://huggingface.co/{detector.model_repo}).

## Layout

```
raw/<session>/frame_00000.jpg …   session.json    what the camera saw, and the provenance
labelled/<session>/frame_*.txt    labels.json     the pre-labeller's boxes (Grounding DINO)
reviewed/<session>/frame_*.txt                    what a person corrected — the training labels
```

Labels are YOLO format: `class cx cy w h`, normalised. An empty file is a frame with no {label} in
it, kept on purpose — a detector that has never seen {detector.false_find}.

**Sessions are the unit.** Frames arrive at 2 Hz, so consecutive frames are near-copies; anything
that splits this data splits it by session, never by frame.

## Sessions

| session | tag | robot | frames | Hz | reviewed | note |
|---|---|---|---|---|---|---|
{table}

```bash
{pull}# everything, into {detector.root}/
{push}# every local session the Hub does not have yet
```
"""


# ── models ───────────────────────────────────────────────────────────────────


def push_model(
    run: Path,
    *,
    tag: str | None = None,
    detector: Profile = DUCK,
    repo: str | None = None,
    private: bool = True,
    stem: str | None = None,
) -> str:
    """Upload a training run's weights under the fixed names, and tag the commit after the run.

    Whatever of `.pt`, `.onnx` and `.rknn` exists is sent — the RKNN arrives later than the other
    two, from `scripts/to_rknn.py`, and pushing the same run again adds it under the same tag by
    moving the tag. `main` follows the last push; a robot follows the newest version-shaped tag.
    """
    from huggingface_hub import CommitOperationAdd

    repo = repo or detector.model_repo
    stem = stem or detector.stem
    weights = run / "weights"
    found = [weights / name for name in MODEL_FILES if (weights / name).exists()]
    if not found:
        raise SystemExit(f"no weights in {weights} — `uv run train --export` writes them")
    tag = tag or run.name
    if not is_version(tag):
        print(
            f"== {tag!r} is not a version tag, so `{detector.update}` never picks it "
            "on its own (only with --version). --tag v<N> for a model meant for robots.",
            file=sys.stderr,
        )
    if not {".rknn", ".onnx"} <= {p.suffix for p in found}:
        print(
            "== no .rknn yet: a robot refuses a tag without both .rknn and .onnx. "
            "Run scripts/to_rknn.py, then push again with the same tag.",
            file=sys.stderr,
        )
    ensure_repo(repo, "model", private=private)

    operations = [
        CommitOperationAdd(path_in_repo=f"{stem}{path.suffix}", path_or_fileobj=str(path))
        for path in found
    ]
    for name in RUN_FILES:
        if (run / name).exists():
            operations.append(
                CommitOperationAdd(
                    path_in_repo=f"runs/{tag}/{name}", path_or_fileobj=str(run / name)
                )
            )
    summary = (
        json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    )
    # A run that brings its own card keeps it: the generated one describes a duck detector trained
    # on this dataset, which is the wrong page for a model that was not (`scripts/person_onnx.py`).
    card = (
        (run / "README.md").read_text()
        if (run / "README.md").exists()
        else model_card(tag, summary, found, detector)
    )
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
    message = f"{tag}: {', '.join(p.name for p in found)}"
    print(f"== pushing {message}", file=sys.stderr)
    hf = api()
    commit = hf.create_commit(
        repo, repo_type="model", operations=operations, commit_message=message
    )
    # Moved rather than refused when it exists: the tag names the run, and the run grows an .rknn.
    hf.create_tag(repo, tag=tag, repo_type="model", revision=commit.oid, exist_ok=True)
    print(f"== https://huggingface.co/{repo}/tree/{tag}", file=sys.stderr)
    return commit.oid


def is_version(tag: str) -> bool:
    """What the robot's updater counts as a version (`updater/src/policy.rs::version_of`):
    an optional leading `v`, then numbers split by `.`, `-` or `_`. `duck-v1` is not one."""
    parts = tag.lstrip("vV").replace("-", ".").replace("_", ".").split(".")
    return all(part.isdigit() for part in parts)


def pull_model(
    *,
    revision: str | None = None,
    detector: Profile = DUCK,
    repo: str | None = None,
    into: Path = WEIGHTS,
    stem: str | None = None,
) -> list[Path]:
    """The current detector (or a tagged one) into `weights/`, every format the Hub has."""
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = repo or detector.model_repo
    stem = stem or detector.stem

    into.mkdir(parents=True, exist_ok=True)
    names = [f for f in list_repo_files(repo, revision=revision) if f.startswith(f"{stem}.")]
    if not names:
        raise SystemExit(f"nothing called {stem}.* in {repo}@{revision or 'main'}")
    paths = [
        Path(hf_hub_download(repo, name, revision=revision, local_dir=str(into))) for name in names
    ]
    for path in paths:
        print(f"   {path}  ({path.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)
    return paths


def model_card(
    tag: str, summary: dict[str, Any], files: list[Path], detector: Profile = DUCK
) -> str:
    sessions = summary.get("sessions") or []
    val = set(summary.get("val_sessions") or [])
    trained_on = (
        "\n".join(f"- `{s}`{' (val)' if s in val else ''}" for s in sessions)
        if sessions
        else "- not recorded for this run"
    )
    metrics = "\n".join(
        f"| {k} | {v} |" for k, v in summary.items() if k not in ("run", "sessions", "val_sessions")
    )
    formats = ", ".join(f"`{detector.stem}{p.suffix}`" for p in files)
    data = detector.dataset_repo
    pull = f"uv run model pull{detector.flag} ".ljust(34)
    return f"""---
license: apache-2.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
  - robotics
  - microduck
  - yolo
  - rknn
datasets:
  - {detector.dataset_repo}
---

# Microduck {detector.name} detector

{detector.finds} One class, `{detector.label}`, 320×320 letterboxed input,
2100 candidate boxes out; trained with
[pollen-robotics/duck_detector](https://github.com/pollen-robotics/duck_detector) on
[`{data}`](https://huggingface.co/datasets/{data}) and run on the robot by
`duck-detect` in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

Current run: **`{tag}`** — {formats}. Every run is a git tag on this repo; `main` is the latest,
and a robot installs the newest version-shaped tag (`v2`, …) with `{detector.update}`.

| metric | value |
|---|---|
{metrics}

Trained on these sessions of the dataset, whole sessions held out for validation:

{trained_on}

`{detector.stem}.rknn` is INT8 for the RK3566's NPU, quantised against real frames; `.onnx` is the
float model it came from (static shapes, opset 12), and `.pt` is the ultralytics checkpoint.
**The int8 output carries its own scale**, so a confidence threshold has to be set against the
RKNN, not inherited from the float model.

```bash
{pull}# weights/{detector.stem}.* from main
uv run model pull{detector.flag} --revision {tag}
```
"""
