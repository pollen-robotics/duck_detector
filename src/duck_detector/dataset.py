"""Assemble the reviewed sessions into a YOLO dataset, split by session.

**The split is the whole reason this file exists.** Frames arrive at 2 Hz, so consecutive ones are
the same picture with the duck a centimetre further on. Split those at random and near-copies land
on both sides: the val score then measures memorisation, comes out high, and the model is bad on
the robot for reasons the numbers never showed. Whole sessions go to one side or the other.

    uv run dataset build                          # every reviewed session, newest held out
    uv run dataset build --val <session> ...      # or name what is held out
    uv run dataset build --tag kitchen --tag hall # only sessions with these tags
    uv run dataset build --sessions <a> <b> ...   # or name the sessions themselves
    uv run dataset build --exclude <session> ...  # everything but these
    uv run dataset build --smoke                  # one session, split by frame, for plumbing only

One dataset from many sessions is the normal case, and the selection is the other half of the
split: which rooms, which robots and which days are in a model is what `build.json` records, and
`train --push` carries that record onto the Hub beside the weights.
    uv run dataset push [session ...]             # sessions to the Hub, see hub.py
    uv run dataset pull [session ...]             # and back

Images are symlinked rather than copied: the frames stay the one copy in `datasets/raw/`, and a
rebuild costs nothing.

`--detector object` does all of the above for another detector (`detectors.py`): its sessions under
`datasets/object/`, its dataset there in `yolo/`, its own repo on the Hub.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from duck_detector import detectors
from duck_detector.detectors import DUCK, Profile

# The duck's, kept under their old names for whoever imports them.
DATASETS = DUCK.root
OUT = DUCK.yolo
CLASS = DUCK.label


@dataclass
class Labelled:
    """One session's frames that have labels, and where they came from."""

    session: str
    frames: list[tuple[Path, Path]]  # (image, label)
    reviewed: bool
    tag: str | None = None

    @property
    def boxes(self) -> int:
        return sum(
            len([line for line in label.read_text().splitlines() if line.strip()])
            for _, label in self.frames
        )


def select(
    sessions: list[Labelled],
    *,
    names: list[str] | None = None,
    tags: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[Labelled]:
    """The sessions a build is made of: all of them unless named, tagged, or excluded.

    A name matches a session exactly; a tag matches the `tag` field of its `session.json`, so
    `--tag kitchen` gets every kitchen session whatever day it was shot. Names and tags widen the
    selection; exclusions narrow it afterwards.
    """
    chosen = sessions
    if names or tags:
        wanted = set(names or [])
        chosen = [s for s in chosen if s.session in wanted or s.tag in set(tags or [])]
        missing = wanted - {s.session for s in chosen}
        if missing:
            raise SystemExit(f"no labelled session called: {', '.join(sorted(missing))}")
    if exclude:
        chosen = [s for s in chosen if s.session not in set(exclude)]
    return chosen


def session_tag(session: str, detector: Profile = DUCK) -> str | None:
    record = detector.raw / session / "session.json"
    if not record.exists():
        return None
    try:
        return json.loads(record.read_text()).get("tag")
    except ValueError:
        return None


def find(source: str, detector: Profile = DUCK) -> list[Labelled]:
    """Sessions with labels, preferring corrected ones over the pre-labeller's."""
    found = []
    for kind in ("reviewed", "labelled") if source == "auto" else (source,):
        for directory in sorted((detector.root / kind).glob("*")):
            if not directory.is_dir() or any(f.session == directory.name for f in found):
                continue
            raw = detector.raw / directory.name
            # Refused, not skipped: a session of another detector in this tree means something was
            # moved or pulled wrong, and a dataset quietly built without it hides that.
            detectors.check_session(raw, detector)
            pairs = []
            for label in sorted(directory.glob("frame_*.txt")):
                image = raw / f"{label.stem}.jpg"
                if image.exists():
                    pairs.append((image, label))
            if pairs:
                found.append(
                    Labelled(
                        directory.name,
                        pairs,
                        reviewed=kind == "reviewed",
                        tag=session_tag(directory.name, detector),
                    )
                )
    return found


def build(sessions: list[Labelled], val: set[str], smoke: bool, detector: Profile = DUCK) -> dict:
    out = detector.yolo
    if out.exists():
        shutil.rmtree(out)

    counts = {"train": 0, "val": 0}
    for session in sessions:
        for index, (image, label) in enumerate(session.frames):
            # A smoke build has one session, so it splits by frame — every fifth to val. Wrong for
            # a number anybody quotes, which is why `data.yaml` says so in a comment.
            if smoke:
                split = "val" if index % 5 == 0 else "train"
            else:
                split = "val" if session.session in val else "train"
            for kind, source in (("images", image), ("labels", label)):
                target = out / split / kind / f"{session.session}__{source.name}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source.resolve())
            counts[split] += 1

    note = (
        "# SMOKE BUILD: one session split by frame. Consecutive frames are near-copies, so the\n"
        "# val score here measures memorisation. For plumbing only.\n"
        if smoke
        else "# Split by session: whole sessions are held out, never frames.\n"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        note + f"path: {out.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "names:\n"
        f"  0: {detector.label}\n"
    )
    summary = {
        "train_frames": counts["train"],
        "val_frames": counts["val"],
        "smoke": smoke,
        "sessions": [
            {
                "session": s.session,
                "tag": s.tag,
                "frames": len(s.frames),
                "boxes": s.boxes,
                "reviewed": s.reviewed,
                "split": "by-frame" if smoke else ("val" if s.session in val else "train"),
            }
            for s in sessions
        ],
    }
    (out / "build.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble a YOLO dataset from reviewed sessions.")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", default="auto", choices=["auto", "reviewed", "labelled"])
    b.add_argument("--val", nargs="*", default=[], help="sessions to hold out; default the newest")
    b.add_argument("--sessions", nargs="*", default=[], help="only these sessions; default all")
    b.add_argument("--tag", action="append", default=[], help="only sessions with this tag")
    b.add_argument("--exclude", nargs="*", default=[], help="leave these sessions out")
    b.add_argument(
        "--smoke",
        action="store_true",
        help="allow a single session, split by frame — plumbing only, never a number to quote",
    )
    push = sub.add_parser("push", help="upload sessions to the Hub; default every local one")
    push.add_argument("sessions", nargs="*")
    push.add_argument("--force", action="store_true", help="resend frames the Hub already has")
    push.add_argument("--public", action="store_true", help="create the repo public, if creating")
    pull = sub.add_parser("pull", help="download sessions from the Hub; default all of them")
    pull.add_argument("sessions", nargs="*")
    for p in (push, pull):
        p.add_argument("--repo", default=None, help="dataset repo; default the detector's")
    detectors.add_argument(parser, b, push, pull)
    args = parser.parse_args()
    detector = detectors.get(args.detector)

    if args.command in ("push", "pull"):
        from duck_detector import hub

        if args.command == "push":
            hub.push_sessions(
                args.sessions or None,
                detector=detector,
                repo=args.repo,
                private=not args.public,
                force=args.force,
            )
        else:
            hub.pull_sessions(args.sessions or None, detector=detector, repo=args.repo)
        return

    sessions = find(args.source, detector)
    if not sessions:
        raise SystemExit(
            f"no labelled sessions. `uv run dataset pull{detector.flag}` fetches the ones on the "
            f"Hub; `uv run review {detector.raw}/<session>{detector.flag}` corrects a new one."
        )
    sessions = select(sessions, names=args.sessions, tags=args.tag, exclude=args.exclude)
    if not sessions:
        raise SystemExit("the selection left no sessions")
    unreviewed = [s.session for s in sessions if not s.reviewed]
    if unreviewed:
        print(
            f"warning: using the pre-labeller's boxes for {', '.join(unreviewed)} — not corrected"
        )

    val = set(args.val)
    if not args.smoke:
        if len(sessions) < 2:
            raise SystemExit(
                "one session cannot be split by session, and splitting it by frame reports a score "
                "the model has not earned. Capture another session, or pass --smoke to build one "
                "for plumbing."
            )
        if not val:
            # Newest by name, which is a timestamp.
            val = {sorted(s.session for s in sessions)[-1]}
        missing = val - {s.session for s in sessions}
        if missing:
            raise SystemExit(f"no such session: {', '.join(sorted(missing))}")

    summary = build(sessions, val, args.smoke, detector)
    print(json.dumps(summary, indent=2))
    print(f"\n{detector.data_yaml}")


if __name__ == "__main__":
    main()
