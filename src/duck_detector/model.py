"""The trained detector, to and from the Hub.

    uv run model push runs/detect/duck --tag v4    # the next version (v3 is current); main follows
    uv run model pull                              # weights/duck_detect.{pt,onnx,rknn} from main
    uv run model pull --revision duck-v1
    uv run model push runs/detect/object --detector object --tag v1   # another detector's repo

`train --push` does the first of these when training finishes; `scripts/to_rknn.py` says to run it
again once the `.rknn` exists, which adds that file under the same tag. See `hub.py` for the layout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from duck_detector import detectors, hub


def main() -> None:
    parser = argparse.ArgumentParser(description="Push or pull the detector's weights on the Hub.")
    # Accepted before or after the subcommand: `model push run --repo …` is how it gets typed.
    # The subcommand's copies only set a value when given, so they never undo one given before.
    hub_options = argparse.ArgumentParser(add_help=False)
    for target, default in ((parser, None), (hub_options, argparse.SUPPRESS)):
        target.add_argument("--repo", default=default, help="default: the detector's model repo")
        target.add_argument(
            "--stem",
            default=default,
            help="file names on the Hub: <stem>.rknn, <stem>.onnx; default: the detector's",
        )
    sub = parser.add_subparsers(dest="command", required=True)

    push = sub.add_parser(
        "push", parents=[hub_options], help="upload a run's weights, tagged with the run's name"
    )
    push.add_argument("run", type=Path, help="a runs/detect/<name> directory")
    push.add_argument("--tag", help="default: the run directory's name")
    push.add_argument("--public", action="store_true", help="create the repo public, if creating")

    pull = sub.add_parser("pull", parents=[hub_options], help="download the weights into weights/")
    pull.add_argument("--revision", help="a tag or commit; default main")
    pull.add_argument("--into", type=Path, default=hub.WEIGHTS)

    detectors.add_argument(parser, push, pull)
    args = parser.parse_args()
    # `--repo` and `--stem` still win, which is how the person model is pushed: it has no profile.
    detector = detectors.get(args.detector)
    if args.command == "push":
        hub.push_model(
            args.run,
            tag=args.tag,
            detector=detector,
            repo=args.repo,
            private=not args.public,
            stem=args.stem,
        )
    else:
        hub.pull_model(
            revision=args.revision,
            detector=detector,
            repo=args.repo,
            into=args.into,
            stem=args.stem,
        )


if __name__ == "__main__":
    main()
