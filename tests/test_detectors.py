"""Two detectors through one pipeline: the duck exactly where it was, the object never beside it."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from duck_detector import (
    agreement,
    autolabel,
    capture,
    dataset,
    detectors,
    hub,
    model,
    prelabel,
    review,
    torchsetup,
    train,
    watch,
)
from duck_detector.detectors import DUCK, OBJECT

DUCK_SESSION = "20260101T000000Z_a_graphite"
OBJECT_SESSION = "20261211T000000Z_cap_cream"


def make_session(tmp_path, profile, name, *, frames=4, belongs=None):
    """A captured and pre-labelled session in `profile`'s tree, recorded as `belongs`'s."""
    belongs = belongs or profile
    raw = tmp_path / profile.raw / name
    raw.mkdir(parents=True)
    labelled = tmp_path / profile.labelled / name
    labelled.mkdir(parents=True)
    records = []
    for i in range(frames):
        Image.new("RGB", (1280, 720), "grey").save(raw / f"frame_{i:05d}.jpg")
        (labelled / f"frame_{i:05d}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        records.append(
            {"frame": f"frame_{i:05d}.jpg", "boxes": [{"box": [576, 324, 704, 396], "score": 0.5}]}
        )
    (labelled / "labels.json").write_text(
        json.dumps({"model": "test", "prompt": "p", "threshold": 0.3, "frames": records})
    )
    record = {"session": name, "tag": "desk", "robot": "cream", "frames": frames, "hz": 2.0}
    if belongs is not DUCK:
        record["detector"] = belongs.name
    (raw / "session.json").write_text(json.dumps(record))
    return raw


class FakeApi:
    """The Hub, remembering what it was asked instead of doing it."""

    def __init__(self):
        self.repos, self.commits, self.cards, self.tags = [], [], [], []

    def create_repo(self, repo, **kwargs):
        self.repos.append((repo, kwargs["repo_type"]))

    def create_commit(self, repo, *, repo_type, operations, commit_message):
        self.commits.append((repo, repo_type, [op.path_in_repo for op in operations]))
        return types.SimpleNamespace(oid="abc")

    def upload_file(self, **kwargs):
        self.cards.append((kwargs["repo_id"], kwargs["path_or_fileobj"].decode()))

    def create_tag(self, repo, **kwargs):
        self.tags.append((repo, kwargs["tag"]))


@pytest.fixture
def fake_hub(monkeypatch):
    fake = FakeApi()
    monkeypatch.setattr(hub, "api", lambda: fake)
    monkeypatch.setattr(hub, "hub_files", lambda repo: set())
    return fake


# ── the profiles ─────────────────────────────────────────────────────────────


def test_the_duck_is_the_default_and_is_where_it_was():
    """The duck path is in production: every one of these is a path or a name something reads."""
    assert detectors.get(None) is DUCK and detectors.DEFAULT == "duck"
    assert DUCK.label == "duck"
    assert DUCK.prompt == "a small robot. a toy robot."
    assert DUCK.dataset_repo == "pollen-robotics/microduck-duck-detector-dataset"
    assert DUCK.model_repo == "pollen-robotics/microduck-duck-detector"
    assert (DUCK.stem, DUCK.run) == ("duck_detect", "duck")
    assert [str(p) for p in (DUCK.raw, DUCK.labelled, DUCK.reviewed, DUCK.review)] == [
        "datasets/raw",
        "datasets/labelled",
        "datasets/reviewed",
        "datasets/review",
    ]
    assert str(DUCK.data_yaml) == "datasets/yolo/data.yaml"
    assert str(DUCK.predicted) == "datasets/predicted"
    assert DUCK.flag == ""
    # And the names other modules have always exported still say the same thing.
    assert hub.DATASET_REPO == DUCK.dataset_repo and hub.MODEL_REPO == DUCK.model_repo
    assert hub.MODEL_STEM == "duck_detect" and dataset.CLASS == review.CLASS == "duck"
    assert autolabel.PROMPT == DUCK.prompt
    assert str(capture.DEFAULT_ROOT) == "datasets/raw" and str(train.DATA) == str(DUCK.data_yaml)


def test_the_object_detector_has_its_own_of_everything():
    assert detectors.get("object") is OBJECT
    assert OBJECT.label == "object"
    assert OBJECT.dataset_repo == "pollen-robotics/microduck-object-detector-dataset"
    assert OBJECT.model_repo == "pollen-robotics/microduck-object-detector"
    assert (OBJECT.stem, OBJECT.run) == ("object_detect", "object")
    assert str(OBJECT.raw) == "datasets/object/raw"
    assert str(OBJECT.reviewed) == "datasets/object/reviewed"
    assert str(OBJECT.data_yaml) == "datasets/object/yolo/data.yaml"
    assert OBJECT.flag == " --detector object"
    assert OBJECT.update == "robotctl detector update object"
    # Nothing of one is anything of the other.
    for field in ("label", "prompt", "dataset_repo", "model_repo", "stem", "run", "root"):
        assert getattr(OBJECT, field) != getattr(DUCK, field), field
    with pytest.raises(SystemExit, match="no detector called 'cat'"):
        detectors.get("cat")


def test_every_noun_in_a_prompt_is_a_query():
    """`autolabel.py`'s rule: noun phrases only, and none that is the room. "floor" in the object
    prompt would be found in every frame, with a box the size of the frame."""
    for profile in detectors.PROFILES.values():
        phrases = [p.strip() for p in profile.prompt.split(".") if p.strip()]
        assert phrases and profile.prompt.endswith("."), profile.prompt
        for word in ("floor", "ground", "carpet", "table", "room", " on ", " in "):
            assert word not in f" {profile.prompt} ", (profile.name, word)


# ── capture ──────────────────────────────────────────────────────────────────


def record(detector=None):
    kwargs = {} if detector is None else {"detector": detector}
    return capture.Session(
        session="s",
        tag="t",
        robot="r",
        serial="x",
        frames=1,
        hz=2.0,
        seconds=1,
        width=1280,
        height=720,
        rotate=0,
        mount_rotate=0,
        started_utc="s",
        release="1",
        note="",
        **kwargs,
    )


def test_a_session_says_which_detector_it_is_for(tmp_path):
    record().write(tmp_path / "duck.json")
    assert "detector" not in json.loads((tmp_path / "duck.json").read_text()), (
        "a duck's session.json is written as it always was"
    )
    record("object").write(tmp_path / "session.json")
    assert json.loads((tmp_path / "session.json").read_text())["detector"] == "object"
    assert detectors.of_session(tmp_path) == "object"
    assert detectors.of_session(tmp_path / "nowhere") == "duck", "no record means a duck's"


@pytest.mark.parametrize(
    ("argv", "root", "name"),
    [
        (["capture", "--tag", "t"], "datasets/raw", "duck"),
        (["capture", "--tag", "t", "--detector", "object"], "datasets/object/raw", "object"),
        (["capture", "--tag", "t", "--detector", "object", "--root", "/x"], "/x", "object"),
    ],
)
def test_capture_lands_in_the_detectors_tree(monkeypatch, argv, root, name):
    seen = {}
    monkeypatch.setattr(capture, "capture", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv", argv)
    capture.main()
    assert (seen["root"], seen["detector"]) == (root, name)


# ── review ───────────────────────────────────────────────────────────────────


def test_review_draws_the_detectors_label_in_the_detectors_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = make_session(tmp_path, OBJECT, OBJECT_SESSION)
    review.prepare(raw, tmp_path / OBJECT.labelled / OBJECT_SESSION, OBJECT)

    tasks = json.loads(
        (tmp_path / "datasets/object/review" / OBJECT_SESSION / "tasks.json").read_text()
    )
    assert tasks[0]["predictions"][0]["result"][0]["value"]["rectanglelabels"] == ["object"]
    # Served relative to the object tree, which is Label Studio's document root for this run.
    assert tasks[0]["data"]["image"] == f"/data/local-files/?d=raw/{OBJECT_SESSION}/frame_00000.jpg"
    assert '<Label value="object"' in review.label_config(OBJECT)
    assert (
        '<Label value="duck"' in review.label_config()
        and review.LABEL_CONFIG == review.label_config()
    )

    export = tmp_path / "export.json"
    export.write_text(
        json.dumps(
            [
                {
                    "meta": {"session": OBJECT_SESSION, "frame": "frame_00000.jpg"},
                    "annotations": [{"result": []}],
                }
            ]
        )
    )
    review.import_export(export, OBJECT)
    assert (tmp_path / "datasets/object/reviewed" / OBJECT_SESSION / "frame_00000.txt").exists()
    assert not (tmp_path / "datasets/reviewed").exists(), "nothing of it among the duck's labels"


def test_review_refuses_a_session_of_the_other_detector(tmp_path, monkeypatch):
    """The mistake waiting to happen: `review datasets/object/raw/<s>` without `--detector`."""
    monkeypatch.chdir(tmp_path)
    make_session(tmp_path, OBJECT, OBJECT_SESSION)
    make_session(tmp_path, DUCK, DUCK_SESSION)
    monkeypatch.setattr(review, "run", lambda *a, **k: pytest.fail("review went ahead"))

    monkeypatch.setattr(sys, "argv", ["review", f"datasets/object/raw/{OBJECT_SESSION}"])
    with pytest.raises(SystemExit, match="for the object detector.*--detector object"):
        review.main()
    monkeypatch.setattr(
        sys, "argv", ["review", f"datasets/raw/{DUCK_SESSION}", "--detector", "object"]
    )
    with pytest.raises(SystemExit, match="for the duck detector"):
        review.main()


def test_the_pre_labeller_is_asked_with_the_detectors_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    asked = []

    def detect(processor, model, image, device, threshold, prompt, max_area):
        asked.append((prompt, threshold, max_area))
        return [([10.0, 10.0, 40.0, 40.0], 0.9, "a bottle cap")]

    monkeypatch.setattr(torchsetup, "prepare_cuda", lambda **k: "cpu")
    monkeypatch.setattr(autolabel, "load", lambda device: (None, None))
    monkeypatch.setattr(autolabel, "detect", detect)

    for profile, name in ((DUCK, DUCK_SESSION), (OBJECT, OBJECT_SESSION)):
        raw = make_session(tmp_path, profile, name, frames=1)
        out = tmp_path / "out" / profile.name
        autolabel.run(raw, out, detector=profile, prelabeller="dino")
        assert json.loads((out / "labels.json").read_text())["prompt"] == profile.prompt
    # The duck's numbers are the ones it always had; the object's are its own.
    assert asked == [(DUCK.prompt, 0.30, 0.45), (OBJECT.prompt, 0.25, 0.10)]


# ── dataset ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("profile", "argv"),
    [
        (DUCK, ["dataset", "build"]),
        (OBJECT, ["dataset", "build", "--detector", "object"]),
        (OBJECT, ["dataset", "--detector", "object", "build"]),
    ],
)
def test_the_dataset_names_the_detectors_class(tmp_path, monkeypatch, profile, argv):
    monkeypatch.chdir(tmp_path)
    make_session(tmp_path, profile, "20260101T000000Z_a_x")
    make_session(tmp_path, profile, "20260102T000000Z_b_x")
    monkeypatch.setattr(sys, "argv", argv)
    dataset.main()

    yaml = (tmp_path / profile.data_yaml).read_text()
    assert yaml.endswith(f"names:\n  0: {profile.label}\n")
    assert f"path: {(tmp_path / profile.yolo).resolve()}\n" in yaml
    build = json.loads((tmp_path / profile.yolo / "build.json").read_text())
    assert len(build["sessions"]) == 2
    other = OBJECT if profile is DUCK else DUCK
    assert not (tmp_path / other.yolo).exists(), "one detector's build writes nothing of another's"


def test_each_build_sees_only_its_own_sessions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("20260101T000000Z_a_x", "20260102T000000Z_b_x"):
        make_session(tmp_path, DUCK, name)
    for name in ("20260103T000000Z_c_x", "20260104T000000Z_d_x", "20260105T000000Z_e_x"):
        make_session(tmp_path, OBJECT, name)

    assert [s.session[-3:] for s in dataset.find("auto")] == ["a_x", "b_x"]
    assert [s.session[-3:] for s in dataset.find("auto", OBJECT)] == ["c_x", "d_x", "e_x"]
    monkeypatch.setattr(sys, "argv", ["dataset", "build"])
    dataset.main()
    images = [p.name for p in (tmp_path / "datasets/yolo").rglob("*.jpg")]
    assert len(images) == 8 and not any("_c_x" in n or "_d_x" in n or "_e_x" in n for n in images)


def test_a_session_in_the_wrong_tree_is_refused(tmp_path, monkeypatch, fake_hub):
    """Moved by hand, or pulled from the wrong repo: it must stop the build and the push, not be
    labelled as the other class or uploaded beside it."""
    monkeypatch.chdir(tmp_path)
    make_session(tmp_path, DUCK, DUCK_SESSION)
    make_session(tmp_path, DUCK, OBJECT_SESSION, belongs=OBJECT)
    make_session(tmp_path, OBJECT, "20260103T000000Z_c_x")
    make_session(tmp_path, OBJECT, "20260104T000000Z_duck_x", belongs=DUCK)

    monkeypatch.setattr(sys, "argv", ["dataset", "build"])
    with pytest.raises(SystemExit, match="for the object detector, not the duck one"):
        dataset.main()
    monkeypatch.setattr(sys, "argv", ["dataset", "build", "--detector", "object"])
    with pytest.raises(SystemExit, match="for the duck detector, not the object one"):
        dataset.main()

    with pytest.raises(SystemExit, match="for the object detector"):
        hub.push_sessions()
    with pytest.raises(SystemExit, match="for the duck detector"):
        hub.push_sessions(detector=OBJECT)
    assert fake_hub.repos == [] and fake_hub.commits == [], "refused before anything was created"


# ── the Hub ──────────────────────────────────────────────────────────────────


def test_sessions_go_to_the_detectors_dataset(tmp_path, monkeypatch, fake_hub):
    monkeypatch.chdir(tmp_path)
    make_session(tmp_path, DUCK, DUCK_SESSION, frames=1)
    make_session(tmp_path, OBJECT, OBJECT_SESSION, frames=1)

    monkeypatch.setattr(sys, "argv", ["dataset", "push"])
    dataset.main()
    monkeypatch.setattr(sys, "argv", ["dataset", "push", "--detector", "object"])
    dataset.main()

    (duck_repo, _, duck_paths), (object_repo, _, object_paths) = fake_hub.commits
    assert duck_repo == "pollen-robotics/microduck-duck-detector-dataset"
    assert object_repo == "pollen-robotics/microduck-object-detector-dataset"
    # The same layout inside each repo, and only its own sessions.
    assert f"raw/{DUCK_SESSION}/frame_00000.jpg" in duck_paths
    assert f"raw/{OBJECT_SESSION}/frame_00000.jpg" in object_paths
    assert not any(OBJECT_SESSION in p or p.startswith("object/") for p in duck_paths)
    assert not any(DUCK_SESSION in p for p in object_paths)

    cards = dict(fake_hub.cards)
    assert "One class,\n`duck`." in cards[duck_repo] and "# Microducks, seen" in cards[duck_repo]
    assert "One class,\n`object`." in cards[object_repo]
    assert "pollen-robotics/microduck-object-detector]" not in cards[duck_repo]
    assert "uv run dataset pull --detector object" in cards[object_repo]


def test_pull_brings_a_detectors_sessions_into_its_own_tree(monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, **k: calls.append((repo, k["local_dir"])) or k["local_dir"],
    )
    for argv in (["dataset", "pull"], ["dataset", "pull", "--detector", "object"]):
        monkeypatch.setattr(sys, "argv", argv)
        dataset.main()
    assert calls == [
        ("pollen-robotics/microduck-duck-detector-dataset", "datasets"),
        ("pollen-robotics/microduck-object-detector-dataset", "datasets/object"),
    ]


@pytest.mark.parametrize(
    ("argv", "repo", "stem"),
    [
        (
            ["model", "push", "RUN", "--tag", "v4"],
            "pollen-robotics/microduck-duck-detector",
            "duck_detect",
        ),
        (
            ["model", "push", "RUN", "--tag", "v1", "--detector", "object"],
            "pollen-robotics/microduck-object-detector",
            "object_detect",
        ),
        (
            ["model", "--detector", "object", "push", "RUN", "--tag", "v1"],
            "pollen-robotics/microduck-object-detector",
            "object_detect",
        ),
        # The person model has no profile: it is still pushed by repo and stem, as before.
        (
            [
                "model",
                "push",
                "RUN",
                "--repo",
                "x/person",
                "--stem",
                "person_detect",
                "--tag",
                "v1",
            ],
            "x/person",
            "person_detect",
        ),
    ],
)
def test_a_model_goes_to_the_detectors_repo_under_its_stem(
    tmp_path, monkeypatch, fake_hub, argv, repo, stem
):
    run = tmp_path / "run"
    (run / "weights").mkdir(parents=True)
    for name in ("best.onnx", "best.rknn"):
        (run / "weights" / name).write_bytes(b"w")
    monkeypatch.setattr(sys, "argv", [str(run) if a == "RUN" else a for a in argv])
    model.main()

    ((pushed_to, repo_type, paths),) = fake_hub.commits
    assert (pushed_to, repo_type) == (repo, "model")
    assert paths == [f"{stem}.onnx", f"{stem}.rknn", "README.md"]
    assert fake_hub.tags == [(repo, argv[argv.index("--tag") + 1])]


def test_the_model_card_is_about_the_detector(tmp_path):
    files = [tmp_path / "best.onnx", tmp_path / "best.rknn"]
    card = hub.model_card("v1", {"map50": 0.9}, files, OBJECT)
    assert "# Microduck object detector" in card
    assert "One class, `object`" in card
    assert "`object_detect.onnx`, `object_detect.rknn`" in card
    assert "pollen-robotics/microduck-object-detector-dataset" in card
    assert "`robotctl detector update object`" in card
    assert "uv run model pull --detector object --revision v1" in card
    assert "duck_detect." not in card and "microduck-duck-detector" not in card
    # And the duck's, with no profile named, still reads as the duck's.
    duck = hub.model_card("v4", {"map50": 0.9}, files)
    assert "# Microduck duck detector" in duck and "`robotctl duck-detector update`" in duck
    assert "object" not in duck.replace("object-detection", "")


# ── train ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("argv", "data", "name"),
    [
        (["train"], "datasets/yolo/data.yaml", "duck"),
        (["train", "--detector", "object"], "datasets/object/yolo/data.yaml", "object"),
        (
            ["train", "--detector", "object", "--name", "object-v2"],
            "datasets/object/yolo/data.yaml",
            "object-v2",
        ),
    ],
)
def test_train_reads_the_detectors_dataset_into_the_detectors_run(
    tmp_path, monkeypatch, argv, data, name
):
    monkeypatch.chdir(tmp_path)
    for profile in (DUCK, OBJECT):
        (tmp_path / profile.yolo).mkdir(parents=True)
        (tmp_path / profile.data_yaml).write_text("# Split by session\n")
    trained = {}

    class YOLO:
        def __init__(self, weights):
            self.trainer = types.SimpleNamespace(save_dir=str(tmp_path / "runs/detect" / name))

        def train(self, **kwargs):
            trained.update(kwargs)
            Path(self.trainer.save_dir).mkdir(parents=True)

        def val(self, **kwargs):
            box = types.SimpleNamespace(map50=0.5, map=0.4, mp=0.6, mr=0.7)
            return types.SimpleNamespace(box=box)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    monkeypatch.setattr(torchsetup, "prepare_cuda", lambda **k: "cpu")
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    assert (trained["data"], trained["name"], trained["imgsz"]) == (data, name, 320)


def test_train_says_which_build_is_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--detector", "object"])
    with pytest.raises(
        SystemExit, match=r"datasets/object/yolo/data.yaml.*build --detector object"
    ):
        train.main()


# ── watch ────────────────────────────────────────────────────────────────────


class FakeModel:
    """A loaded model that finds the same centred box in every frame."""

    conf, imgsz = 0.25, 320

    def __init__(self, label):
        self.label = label

    def boxes(self, image):
        # 0.45..0.55 of a 1280×720 frame: exactly the box `make_session` labels.
        return [((576.0, 324.0, 704.0, 396.0), 0.9)]


def reviewed(tmp_path, profile, name):
    """Corrections for a session: one box the fake model finds, one frame it wrongly fills."""
    out = tmp_path / profile.reviewed / name
    out.mkdir(parents=True)
    (out / "frame_00000.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (out / "frame_00001.txt").write_text("")


def test_the_model_s_class_picks_whose_corrections_it_is_scored_against():
    assert watch.profile_for("duck") is DUCK
    assert watch.profile_for("object") is OBJECT
    assert watch.profile_for("person") is DUCK, "a person model is watched over duck sessions"
    assert watch.profile_for("duck", "object") is OBJECT, "--detector says it outright"


@pytest.mark.parametrize("profile", [DUCK, OBJECT], ids=["duck", "object"])
def test_any_detector_with_corrections_gets_a_score(tmp_path, monkeypatch, capsys, profile):
    monkeypatch.chdir(tmp_path)
    name = "20260101T000000Z_a_x"
    raw = make_session(tmp_path, profile, name)
    reviewed(tmp_path, profile, name)

    out = watch.offline(raw, FakeModel(profile.label), profile=watch.profile_for(profile.label))
    assert out == profile.predicted / name
    numbers = json.loads((tmp_path / out / "score.json").read_text())
    assert numbers == {
        "frames": 2,
        "real": 1,
        "predicted": 2,
        "hit": 1,
        "missed": 0,
        "false": 1,
        "precision": 0.5,
        "recall": 1.0,
    }
    assert f"1 of 1 {profile.label}s found" in capsys.readouterr().out
    assert (tmp_path / out / "sheet.png").exists()


def test_a_model_of_another_class_gets_a_sheet_and_no_score(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    raw = make_session(tmp_path, DUCK, DUCK_SESSION)
    reviewed(tmp_path, DUCK, DUCK_SESSION)
    out = watch.offline(raw, FakeModel("person"), profile=watch.profile_for("person"))
    assert out == Path("datasets/predicted") / f"{DUCK_SESSION}-person"
    assert not (tmp_path / out / "score.json").exists()
    assert (
        "the corrections are of ducks, so a person model gets no score" in capsys.readouterr().out
    )


def test_the_held_out_session_is_looked_for_in_the_detectors_tree(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "build.json").write_text(json.dumps({"sessions": [{"session": "b", "split": "val"}]}))
    assert watch.held_out(run) == Path("datasets/raw/b")
    assert watch.held_out(run, OBJECT) == Path("datasets/object/raw/b")


# ── the RKNN script ──────────────────────────────────────────────────────────


def test_quantisation_calibrates_against_the_detectors_own_frames():
    """The script runs under its own interpreter, outside the package, and still reads the
    profiles — so the object model is never calibrated or checked on frames of ducks."""
    path = Path(__file__).parent.parent / "scripts" / "to_rknn.py"
    spec = importlib.util.spec_from_file_location("to_rknn", path)
    to_rknn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(to_rknn)

    args, detector = to_rknn.arguments(["best.onnx"])
    assert (str(args.raw), str(args.reviewed), detector.label) == (
        "datasets/raw",
        "datasets/reviewed",
        "duck",
    )
    args, detector = to_rknn.arguments(["best.onnx", "--detector", "object"])
    assert (str(args.raw), str(args.reviewed), detector.label) == (
        "datasets/object/raw",
        "datasets/object/reviewed",
        "object",
    )
    args, _ = to_rknn.arguments(["best.onnx", "--detector", "object", "--raw", "elsewhere"])
    assert str(args.raw) == "elsewhere"


# ── what review shows, and a review picked up again ──────────────────────────


def stub_pre_labeller(monkeypatch):
    """Grounding DINO, replaced by something that counts the frames it was shown and boxes each
    as `new`."""
    seen = []

    def detect(processor, model, image, device, threshold, prompt, max_area):
        seen.append(image.size)
        return [([100.0, 100.0, 150.0, 150.0], 0.5, "new")]

    monkeypatch.setattr(torchsetup, "prepare_cuda", lambda **k: "cpu")
    monkeypatch.setattr(autolabel, "load", lambda device: (None, None))
    monkeypatch.setattr(autolabel, "detect", detect)
    # The object detector's own pre-labeller is two real models: replaced whole.
    dino = prelabel.build

    def build(name, detector, device, threshold=None):
        if name == "dino":
            return dino(name, detector, device, threshold)
        look = lambda image: detect(None, None, image, device, threshold, "", 0)  # noqa: E731
        return look, prelabel.describe(name, detector, threshold)

    monkeypatch.setattr(prelabel, "build", build)
    return seen


def test_the_duck_is_triaged_to_fifty_and_the_object_keeps_every_frame(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stub_pre_labeller(monkeypatch)
    assert (DUCK.triage_want, DUCK.triage_negatives) == (40, 10)
    assert (OBJECT.triage_want, OBJECT.triage_negatives) == (None, 0)

    for profile, name, shown in ((DUCK, DUCK_SESSION, 50), (OBJECT, OBJECT_SESSION, 60)):
        raw = make_session(tmp_path, profile, name, frames=60)
        (tmp_path / profile.labelled / name / "labels.json").unlink()
        tasks = review.ensure_prepared(Path(profile.raw) / name, False, profile)
        assert len(json.loads(tasks.read_text())) == shown
        triage = json.loads((raw / "triage.json").read_text())
        assert sum(frame["select"] for frame in triage["frames"]) == shown


def half_triaged(tmp_path, profile, name):
    """A session triaged to its first two frames of four, and pre-labelled for those two."""
    raw = make_session(tmp_path, profile, name, frames=4)
    frames = [
        {"frame": f"frame_{i:05d}.jpg", "sharpness": 1, "content": 1, "select": i < 2, "reason": ""}
        for i in range(4)
    ]
    (raw / "triage.json").write_text(json.dumps({"want": 2, "negatives": 0, "frames": frames}))
    labels = tmp_path / profile.labelled / name / "labels.json"
    loaded = json.loads(labels.read_text())
    loaded["frames"] = loaded["frames"][:2]
    # Drawn by the pre-labeller the profile has today: one drawn by another is drawn again.
    loaded |= prelabel.describe(profile.prelabeller, profile) | {"prompt": profile.prompt}
    labels.write_text(json.dumps(loaded))
    return labels


def test_an_object_review_picked_up_again_gets_the_frames_it_did_not_have(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = stub_pre_labeller(monkeypatch)
    labels = half_triaged(tmp_path, OBJECT, OBJECT_SESSION)
    before = json.loads(labels.read_text())["frames"]

    tasks = review.ensure_prepared(Path(OBJECT.raw) / OBJECT_SESSION, False, OBJECT)

    # Only the two new frames went to the pre-labeller; the two done keep the boxes they had.
    assert len(seen) == 2
    after = json.loads(labels.read_text())["frames"]
    assert after[:2] == before
    assert [record["boxes"][0].get("label") for record in after] == [None, None, "new", "new"]
    assert [record["frame"] for record in after] == [f"frame_{i:05d}.jpg" for i in range(4)]
    tasks = json.loads(tasks.read_text())
    assert len(tasks) == 4

    # And the project is given the frames it lacks, not the ones it holds.
    held = {review.where(task)[1] for task in tasks[:2]}
    assert [review.where(t)[1] for t in review.absent(tasks, held)] == [
        "frame_00002.jpg",
        "frame_00003.jpg",
    ]
    assert review.absent(tasks, {review.where(task)[1] for task in tasks}) == []

    # A second run has nothing left to do.
    review.ensure_prepared(Path(OBJECT.raw) / OBJECT_SESSION, False, OBJECT)
    assert len(seen) == 2


def test_a_duck_session_already_triaged_is_left_as_it_was(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = stub_pre_labeller(monkeypatch)
    half_triaged(tmp_path, DUCK, DUCK_SESSION)
    raw = tmp_path / DUCK.raw / DUCK_SESSION
    before = (raw / "triage.json").read_text()

    tasks = review.ensure_prepared(Path(DUCK.raw) / DUCK_SESSION, False, DUCK)

    assert (raw / "triage.json").read_text() == before
    assert seen == []
    assert len(json.loads(tasks.read_text())) == 2


def test_a_task_that_lost_its_meta_is_still_known_by_its_image():
    task = {"data": {"image": "/data/local-files/?d=raw/some_session/frame_00007.jpg"}}
    assert review.where(task) == ("some_session", "frame_00007.jpg")
    assert review.where({"meta": {"session": "s", "frame": "f.jpg"}}) == ("s", "f.jpg")
    assert review.where({"data": {}}) == (None, None)


# ── comparing pre-labellers ──────────────────────────────────────────────────


def test_clicks_counts_what_a_person_would_do():
    truth = [(0, 0, 10, 10), (20, 20, 30, 30), (50, 50, 60, 60)]
    guesses = [
        (0, 0, 10, 10),  # exactly the first: left alone
        (20, 20, 30, 40),  # the second, twice as tall: IoU 0.5, left alone
        (45, 50, 75, 60),  # the third, three times as wide: dragged into place
        (80, 80, 90, 90),  # nothing there: deleted
    ]
    assert agreement.clicks(truth, guesses) == {
        "accepted": 2,
        "fixed": 1,
        "added": 0,
        "deleted": 1,
    }
    # Nothing drawn: everything is to add. Nothing real: everything is to delete.
    assert agreement.clicks(truth, [])["added"] == 3
    assert agreement.clicks([], guesses)["deleted"] == 4
    # One good box is not spent on a neighbour it merely overlaps.
    assert agreement.clicks([(0, 0, 10, 10), (4, 0, 14, 10)], [(4, 0, 14, 10)]) == {
        "accepted": 1,
        "fixed": 0,
        "added": 1,
        "deleted": 0,
    }


def test_each_detector_has_its_pre_labeller():
    assert DUCK.prelabeller == "dino"
    assert OBJECT.prelabeller == "agreed"
    assert {DUCK.prelabeller, OBJECT.prelabeller} <= set(prelabel.NAMES)


def test_agreed_keeps_the_proposals_the_other_model_also_has():
    cap = ([100.0, 100.0, 160.0, 160.0], 0.4, "a bottle cap")
    slipper = ([300.0, 300.0, 500.0, 420.0], 0.6, "a bottle cap")
    seen_too = ([104.0, 98.0, 162.0, 158.0], 0.06, "object")
    elsewhere = ([700.0, 50.0, 740.0, 90.0], 0.9, "object")
    # The proposer's box and score are kept; the confirmer only has to be there.
    assert prelabel.agree([cap, slipper], [seen_too, elsewhere]) == [cap]
    assert prelabel.agree([cap, slipper], []) == []

    image = Image.new("RGB", (1280, 720))
    sofa = ([0.0, 0.0, 640.0, 360.0], 0.5, "a small object")
    assert prelabel.small([cap, sofa], image, 0.10) == [cap]


def test_agreed_is_confirmed_by_the_detectors_own_model_once_there_is_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    built = []
    box = ([100.0, 100.0, 160.0, 160.0], 0.4, "x")

    def model(kind):
        def make(*args, **kwargs):
            built.append((kind, args[-1] if kind != "trained" else args[1]))
            return lambda image: [box]

        return make

    monkeypatch.setattr(prelabel, "owlv2", model("owlv2"))
    monkeypatch.setattr(prelabel, "grounding_dino", model("dino-base"))
    monkeypatch.setattr(prelabel, "trained", model("trained"))
    image = Image.new("RGB", (1280, 720))

    # No trained model: Grounding DINO base proposes, OWLv2 confirms.
    monkeypatch.setattr(prelabel, "own_model", lambda detector: None)
    look, what = prelabel.build("agreed", OBJECT, "cpu")
    assert built == [("dino-base", prelabel.DINO_PROPOSES), ("owlv2", prelabel.OWL_CONFIRMS)]
    assert look(image) == [box]
    assert "grounding-dino-base" in what["model"]

    # A trained one: OWLv2 proposes, the model confirms at next to nothing.
    built.clear()
    weights = tmp_path / "runs/detect/object/weights/best.pt"
    monkeypatch.setattr(prelabel, "own_model", lambda detector: weights)
    look, what = prelabel.build("agreed", OBJECT, "cpu")
    assert built == [("owlv2", prelabel.OWL_PROPOSES), ("trained", prelabel.MODEL_CONFIRMS)]
    assert str(weights) in what["model"]


def test_the_detectors_own_model_is_found_where_it_was_trained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(settings={"runs_dir": "x"})
    )
    assert prelabel.own_model(OBJECT) is None
    weights = tmp_path / "runs/detect/object/weights/best.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    assert prelabel.own_model(OBJECT) == Path("runs/detect/object/weights/best.pt")
    assert prelabel.own_model(DUCK) is None
    # A model trained for pre-labelling alone comes before the one for robots.
    assist = tmp_path / "runs/detect/object-assist/weights/best.pt"
    assist.parent.mkdir(parents=True)
    assist.touch()
    assert prelabel.own_model(OBJECT) == Path("runs/detect/object-assist/weights/best.pt")


def test_a_tiny_box_is_agreed_on_more_easily_and_drawn_a_little_wider():
    # A brick twenty pixels wide: the two models' boxes barely overlap, and that is enough.
    brick = ([500.0, 400.0, 520.0, 418.0], 0.3, "a lego brick")
    loosely = ([508.0, 404.0, 534.0, 430.0], 0.05, "object")
    assert prelabel.iou(brick[0], loosely[0]) < prelabel.SAME
    pad = prelabel.PAD
    wider = [500.0 - pad, 400.0 - pad, 520.0 + pad, 418.0 + pad]
    assert prelabel.agree([brick], [loosely]) == [(wider, 0.3, "a lego brick")]
    assert prelabel.agree([brick], [([700.0, 400.0, 720.0, 420.0], 0.9, "object")]) == []
    # The same slack is not given to a box of ordinary size.
    pen = ([500.0, 400.0, 600.0, 430.0], 0.3, "a pen")
    half_on = ([560.0, 400.0, 660.0, 430.0], 0.5, "object")
    assert prelabel.agree([pen], [half_on]) == []


def test_the_object_prompt_asks_for_bricks_and_toys():
    assert "a lego brick" in OBJECT.prompt and "a small toy" in OBJECT.prompt
    assert OBJECT.prompt.startswith("a bottle cap. a pen. a small object.")


def test_a_changed_pre_labeller_redraws_only_the_frames_nobody_corrected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = stub_pre_labeller(monkeypatch)
    raw = Path(OBJECT.raw) / OBJECT_SESSION
    labels = half_triaged(tmp_path, OBJECT, OBJECT_SESSION)
    review.ensure_prepared(raw, False, OBJECT)
    assert len(seen) == 2

    # One frame corrected, then a new prompt: the other three are drawn again, and only they.
    reviewed = tmp_path / OBJECT.reviewed / OBJECT_SESSION
    reviewed.mkdir(parents=True, exist_ok=True)
    for old in reviewed.glob("*.txt"):
        old.unlink()
    (reviewed / "frame_00000.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    assert review.corrected(raw, OBJECT) == {"frame_00000.jpg"}
    before = json.loads(labels.read_text())["frames"]
    newer = dataclasses.replace(OBJECT, prompt=OBJECT.prompt + " a marble.")
    review.ensure_prepared(raw, False, newer)
    assert len(seen) == 2 + 3
    after = json.loads(labels.read_text())
    assert after["prompt"] == newer.prompt
    assert after["frames"][0] == before[0]
    assert [record["frame"] for record in after["frames"]] == [r["frame"] for r in before]
    assert (reviewed / "frame_00000.txt").read_text() == "0 0.5 0.5 0.1 0.1\n"

    # And they are today's again: another run looks at nothing.
    review.ensure_prepared(raw, False, newer)
    assert len(seen) == 5


def test_a_project_gives_up_only_uncorrected_tasks_whose_boxes_changed():
    def task(frame, drawn, **more):
        return {"meta": {"session": "s", "frame": frame, "drawn": drawn}, **more}

    wanted = [task("a.jpg", "new"), task("b.jpg", "new"), task("c.jpg", "same"), task("d.jpg", "n")]
    listing = [
        task("a.jpg", "old", id=1, annotations=[]),
        task("b.jpg", "old", id=2, annotations=[{"result": []}]),  # corrected: left alone
        task("c.jpg", "same", id=3, annotations=[]),
        {"meta": {"session": "s", "frame": "d.jpg"}, "id": 4},  # from before tasks said
        task("gone.jpg", "old", id=5, annotations=[]),
    ]
    assert review.outdated(listing, wanted) == [(1, wanted[0]), (4, wanted[3])]
    assert review.stamp([{"a": 1}]) == review.stamp([{"a": 1}]) != review.stamp([])
