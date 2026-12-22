"""Which detector a command is working on: one profile per trainable class.

Every stage used to know it was building the duck detector — the class name, the pre-labeller's
prompt, the repos, the folders. A profile is that knowledge in one place, picked with one option:

    uv run capture --detector object --tag desk-cap-pen
    uv run review datasets/object/raw/<session> --detector object

**`duck` is the default and is what it always was**: the same folders, the same repos, the same
files. Any other profile lives in its own tree, `datasets/<name>/`, and its own pair of Hub repos,
so a session of one detector never sits where another's tools look. The session says which it
belongs to (`"detector"` in `session.json`, absent for a duck's), and `review`, `dataset build`
and `dataset push` refuse one that is in the wrong place rather than train on it.

One class per model, always: the robot's decoder reads `[1, 5, N]`.

No imports beyond the standard library, on purpose: `scripts/to_rknn.py` runs under its own
interpreter with none of this package's dependencies and still reads the profiles.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DATASETS = Path("datasets")


@dataclass(frozen=True)
class Profile:
    """What differs between two detectors built by this pipeline, and nothing else."""

    name: str
    # The one class: in Label Studio, in `data.yaml`, and so in the exported model's names.
    label: str
    # What Grounding DINO is asked for. See the notes above each prompt below before changing one.
    prompt: str
    dataset_repo: str
    model_repo: str
    # File names on the Hub, `<stem>.rknn` and `<stem>.onnx`. The robot derives the stem from the
    # detector's name (`duck` → `duck_detect`), so this is not free to choose.
    stem: str
    # Default run name: `runs/detect/<run>`.
    run: str
    # Where this detector's sessions live locally: `raw/`, `labelled/`, `reviewed/` under it.
    root: Path
    # The words of the two Hub cards that are about the subject rather than the pipeline.
    heading: str
    boxes_on: str
    finds: str
    false_find: str
    # The pre-labeller's two numbers. A box scoring under `threshold` is not drawn, and one
    # covering more than `max_area` of the frame is the room and is dropped.
    threshold: float = 0.30
    max_area: float = 0.45
    # What `review` puts in front of a person: the `want` frames with most in them and
    # `negatives` of the rest, as `triage` ranks them. `None` is every frame.
    triage_want: int | None = 40
    triage_negatives: int = 10
    # Who draws the first boxes: `dino` or `agreed`, both in `prelabel.py` with what each costs
    # a person afterwards.
    prelabeller: str = "dino"

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def labelled(self) -> Path:
        return self.root / "labelled"

    @property
    def reviewed(self) -> Path:
        return self.root / "reviewed"

    @property
    def review(self) -> Path:
        return self.root / "review"

    @property
    def predicted(self) -> Path:
        return self.root / "predicted"

    @property
    def yolo(self) -> Path:
        return self.root / "yolo"

    @property
    def data_yaml(self) -> Path:
        return self.yolo / "data.yaml"

    @property
    def flag(self) -> str:
        """What to add to a command printed for somebody to run: nothing for the default."""
        return "" if self.name == DEFAULT else f" --detector {self.name}"

    @property
    def update(self) -> str:
        """The command that installs it on a robot."""
        if self.name == DEFAULT:
            return "robotctl duck-detector update"
        return f"robotctl detector update {self.name}"


def _repos(name: str) -> tuple[str, str]:
    """The dataset and model repos, by one scheme; `<NAME>_DATASET_REPO` and `<NAME>_MODEL_REPO`
    override them, for a fork or a scratch account."""
    upper = name.upper()
    return (
        os.environ.get(
            f"{upper}_DATASET_REPO", f"pollen-robotics/microduck-{name}-detector-dataset"
        ),
        os.environ.get(f"{upper}_MODEL_REPO", f"pollen-robotics/microduck-{name}-detector"),
    )


# ── the prompts ──────────────────────────────────────────────────────────────
#
# **The prompt is the whole experiment, and every noun in it is a query.** Grounding DINO grounds
# each noun phrase separately, so "a small robot standing on the floor" asked it to find the floor
# as well — and it did, in a third of the frames, with a box the size of the frame. Noun phrases
# only, and nothing in them that is also furniture.

# Colour is deliberately absent: these robots come in blue, white and grey shells, so "yellow duck"
# finds the cushion instead.
DUCK_PROMPT = "a small robot. a toy robot."

# The known objects by name, then one phrase for whatever else is lying there. No "floor", no
# "ground", no "on the …": each would be a query of its own, and the floor fills these frames.
# No colour either: the first cap is orange, the next thing to pick up will not be.
#
# **Looked at on the first two sessions** (11 Dec 2026, one living room, 324 frames; counts by eye
# on 24 of them, 61 objects in view). At 0.30 it boxed 42 of the 61 with 10 wrong boxes. Five
# rewordings were tried on the same frames and none was better by more than the noise: adding
# "a lighter" 40 and 8, naming everything and dropping "a small object" 38 and 8, "a pen. a small
# object." 37 and 7. What each phrase does:
#
# * "a pen" is the strong one: 0.7–0.85 on a pen within a metre, and a box with the shadow in it.
# * "a small object" finds the nondescript things (a grey block, a lighter, the cap) tightly and
#   misses pens. It also boxes a slipper.
# * "a bottle cap" finds the cap about half the time, and is the phrase that calls a slipper a
#   bottle cap at 0.7 and the sofa one at 0.4. It stays because the cap is the object that matters.
#
# What did help is in the profile's two numbers below, not in the words.
#
# The three brick and toy phrases came with the first session of LEGO bricks: OWLv2 asked for the
# first three alone boxed hardly any of them, 15 to 45 pixels wide, and asked for these as well it
# boxes nearly all. On the sessions without a brick they change nothing.
OBJECT_PROMPT = "a bottle cap. a pen. a small object. a lego brick. a toy brick. a small toy."

# 0.25, where the duck's is 0.30: on the same 12 frames the objects found went from 27 of 37 to
# about 35, for about a dozen more boxes to delete (a second, looser box round a thing already
# boxed, and book spines in a blurred frame). Deleting a box is a keystroke; drawing a tight one
# round a 3 cm cap is the slow part of the review.
OBJECT_THRESHOLD = 0.25

# Nothing this detector is for fills a tenth of the frame: a 3 cm cap at 15 cm is 2 %, a pen lying
# across the view at 15 cm perhaps 5 %. Every box over 10 % at 0.30 that was looked at was a sofa,
# a cabinet or a table (52 of 745 over the two sessions), bar one drawn round two pens at once.
OBJECT_MAX_AREA = 0.10


DEFAULT = "duck"

DUCK = Profile(
    name="duck",
    label="duck",
    prompt=DUCK_PROMPT,
    dataset_repo=_repos("duck")[0],
    model_repo=_repos("duck")[1],
    stem="duck_detect",
    run="duck",
    root=DATASETS,
    heading="Microducks, seen by a Microduck",
    boxes_on="the other Microducks in view",
    finds="Finds other Microducks in a Microduck's camera.",
    false_find="an empty room finds ducks in curtains",
)

# Small things lying on the floor that the robot can pick up with its beak. It feeds a grasp
# policy that wants the object's place on the floor to about 2 cm at 15–60 cm, so what matters is
# a tight box on a small thing seen from above, more than finding one across the room.
OBJECT = Profile(
    name="object",
    label="object",
    prompt=OBJECT_PROMPT,
    dataset_repo=_repos("object")[0],
    model_repo=_repos("object")[1],
    stem="object_detect",
    run="object",
    root=DATASETS / "object",
    heading="Small things on the floor, seen by a Microduck",
    boxes_on="the small objects lying on the floor that it could pick up",
    finds="Finds small objects on the floor in front of a Microduck, for it to pick up.",
    false_find="an empty floor finds objects in every scuff and shadow",
    threshold=OBJECT_THRESHOLD,
    max_area=OBJECT_MAX_AREA,
    # Every frame. Triage ranks by edge content, which keeps shelves, furniture and twenty copies
    # of the view from a robot standing still, and drops the blurred frames and the bare floor
    # with a cap on it: the ones this detector is for. On the first two sessions half of what it
    # dropped had two objects or more in it. What cannot be labelled is skipped in Label Studio.
    triage_want=None,
    triage_negatives=0,
    # A quarter of the corrections `dino` leaves, measured on the first three sessions.
    prelabeller="agreed",
)

PROFILES = {profile.name: profile for profile in (DUCK, OBJECT)}


# ── picking one ──────────────────────────────────────────────────────────────


def get(name: str | None) -> Profile:
    try:
        return PROFILES[name or DEFAULT]
    except KeyError:
        raise SystemExit(
            f"no detector called {name!r}; there is {', '.join(sorted(PROFILES))}"
        ) from None


def add_argument(parser, *subparsers) -> None:
    """`--detector`, on a command and on each of its subcommands.

    The subcommands' copies only set a value when given, so `dataset --detector object build` and
    `dataset build --detector object` both work and neither undoes the other.
    """
    import argparse

    for target, default in [(parser, DEFAULT)] + [(sub, argparse.SUPPRESS) for sub in subparsers]:
        target.add_argument(
            "--detector",
            choices=sorted(PROFILES),
            default=default,
            help=f"which detector this is for; {DEFAULT} unless given",
        )


# ── keeping them apart ───────────────────────────────────────────────────────


def of_session(directory: Path) -> str:
    """The detector a captured session belongs to, from its `session.json`.

    A session without the field is a duck's: every session captured before there was a second
    detector, and every duck session since, because the duck's record is written as it always was.
    """
    record = directory / "session.json"
    if not record.exists():
        return DEFAULT
    try:
        return json.loads(record.read_text()).get("detector") or DEFAULT
    except ValueError:
        return DEFAULT


def check_session(directory: Path, profile: Profile) -> None:
    """Refuse to treat one detector's session as another's.

    The folders already keep them apart; this is for the day a session is moved by hand, pulled
    from the wrong repo, or reviewed without `--detector`. A duck labelled `object` trains a
    detector that tells the robot to pick up its friends.
    """
    belongs = of_session(directory)
    if belongs != profile.name:
        raise SystemExit(
            f"{directory} is a session for the {belongs} detector, not the {profile.name} one"
            + (f" — pass --detector {belongs}" if belongs in PROFILES else "")
        )
