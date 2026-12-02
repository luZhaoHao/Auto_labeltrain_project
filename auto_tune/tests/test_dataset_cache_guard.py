"""Derived label caches must never become a training input bypass.

Ultralytics trusts ``labels/<split>.cache`` when its version and its
path/size hash match, so a pickle whose bboxes were edited is loaded even
though every frozen label digest still verifies. These tests pin the launch
boundary guard: the derived cache file is removed (controlled rebuild from the
frozen labels) and only the two controlled cache files are ever touched.
"""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from auto_tune.modules.hpo.subset import (  # noqa: E402
    build_train_subset,
    validate_train_subset,
)
from auto_tune.tests.test_hpo_train_subset import _make_snapshot  # noqa: E402

LABEL_ROW = "0 0.5 0.5 0.2 0.2"
NAMES = {0: "object"}
DATA = {"names": {0: "object"}, "nc": 1}


def _load_dataset(images_dir: Path):
    pytest.importorskip("ultralytics")
    from ultralytics.data.dataset import YOLODataset

    return YOLODataset(
        img_path=str(images_dir), data=dict(DATA), imgsz=64, augment=False)


def _tamper_cache_bbox_x(cache_path: Path, column: int, value: float) -> None:
    payload = np.load(cache_path, allow_pickle=True).item()
    payload["labels"][0]["bboxes"][0, column] = value
    with cache_path.open("wb") as fh:
        np.save(fh, payload)


def _snapshot_and_subset(tmp_path: Path):
    snap = _make_snapshot(
        tmp_path, [[LABEL_ROW]] * 4, [[LABEL_ROW]], dict(NAMES))
    binding = build_train_subset(
        snap, 50, 42, subset_root=tmp_path / "subsets",
        study_id="hpo_" + "c" * 32)
    return snap, binding


def test_tampered_cache_is_trusted_by_ultralytics_without_a_guard(tmp_path):
    """Fix-independent characterization: a same-size cache edit is loaded.

    This is the RED evidence for the launch guard (and mirrors
    ``.codex-docx-qa/probe_cache_boundary.py``): the official cache hash only
    covers file paths and sizes, so editing bbox values in the pickle is
    invisible to it.
    """
    snap, binding = _snapshot_and_subset(tmp_path)
    subset_root = Path(binding.subset_path)
    snapshot_root = Path(snap.snapshot_path)

    _load_dataset(subset_root / "images" / "train")
    _load_dataset(snapshot_root / "images" / "val")
    train_cache = subset_root / "labels" / "train.cache"
    val_cache = snapshot_root / "labels" / "val.cache"
    _tamper_cache_bbox_x(train_cache, 0, 0.9)
    _tamper_cache_bbox_x(val_cache, 0, 0.9)

    validate_train_subset(
        binding,
        snapshot_path=snapshot_root,
        source_data_yaml_path=snap.data_yaml_path,
        verify_content=True,
    )
    train = _load_dataset(subset_root / "images" / "train")
    val = _load_dataset(snapshot_root / "images" / "val")
    assert abs(float(train.labels[0]["bboxes"][0, 0]) - 0.9) < 1e-5
    assert abs(float(val.labels[0]["bboxes"][0, 0]) - 0.9) < 1e-5


def test_launch_guard_removes_tampered_train_and_val_caches(tmp_path):
    """RED: a tampered cache must be rebuilt from the frozen labels at launch."""
    from auto_tune.modules.dataset_snapshot.cache_guard import (
        purge_derived_dataset_caches,
    )

    snap, binding = _snapshot_and_subset(tmp_path)
    subset_root = Path(binding.subset_path)
    snapshot_root = Path(snap.snapshot_path)

    # First Ultralytics load writes the official caches.
    _load_dataset(subset_root / "images" / "train")
    _load_dataset(snapshot_root / "images" / "val")
    train_cache = subset_root / "labels" / "train.cache"
    val_cache = snapshot_root / "labels" / "val.cache"
    assert train_cache.is_file() and val_cache.is_file()

    _tamper_cache_bbox_x(train_cache, 0, 0.9)
    _tamper_cache_bbox_x(val_cache, 0, 0.9)

    # The frozen sample/label digests are untouched, so content validation
    # alone cannot see the tampered cache (this is the actual bug).
    validate_train_subset(
        binding,
        snapshot_path=snapshot_root,
        source_data_yaml_path=snap.data_yaml_path,
        verify_content=True,
    )

    removed = purge_derived_dataset_caches([subset_root, snapshot_root])
    assert train_cache in removed and val_cache in removed
    assert not train_cache.exists() and not val_cache.exists()

    train = _load_dataset(subset_root / "images" / "train")
    val = _load_dataset(snapshot_root / "images" / "val")
    assert abs(float(train.labels[0]["bboxes"][0, 0]) - 0.5) < 1e-5
    assert abs(float(val.labels[0]["bboxes"][0, 0]) - 0.5) < 1e-5

    # The frozen labels are still byte-for-byte the originals.
    for label in (subset_root / "labels" / "train").glob("*.txt"):
        assert label.read_text(encoding="utf-8").strip() == LABEL_ROW
    for label in (snapshot_root / "labels" / "val").glob("*.txt"):
        assert label.read_text(encoding="utf-8").strip() == LABEL_ROW


def test_guard_is_idempotent_when_no_cache_exists(tmp_path):
    from auto_tune.modules.dataset_snapshot.cache_guard import (
        purge_derived_dataset_caches,
    )

    root = tmp_path / "data"
    (root / "labels").mkdir(parents=True)
    (root / "images").mkdir()
    assert purge_derived_dataset_caches([root]) == []


def test_guard_rejects_linked_cache_and_keeps_outside_target(tmp_path):
    from auto_tune.modules.dataset_snapshot.cache_guard import (
        DerivedCacheError,
        purge_derived_dataset_caches,
    )

    root = tmp_path / "data"
    (root / "labels").mkdir(parents=True)
    outside = tmp_path / "outside.cache"
    outside.write_bytes(b"do not delete")
    link = root / "labels" / "train.cache"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable on this host")

    with pytest.raises(DerivedCacheError):
        purge_derived_dataset_caches([root])
    assert outside.read_bytes() == b"do not delete"
    assert link.is_symlink()


def test_guard_rejects_linked_labels_directory(tmp_path):
    from auto_tune.modules.dataset_snapshot.cache_guard import (
        DerivedCacheError,
        purge_derived_dataset_caches,
    )

    root = tmp_path / "data"
    root.mkdir()
    outside_labels = tmp_path / "outside_labels"
    outside_labels.mkdir()
    (outside_labels / "train.cache").write_bytes(b"outside")
    try:
        (root / "labels").symlink_to(outside_labels, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable on this host")

    with pytest.raises(DerivedCacheError):
        purge_derived_dataset_caches([root])
    assert (outside_labels / "train.cache").read_bytes() == b"outside"


def test_guard_rejects_a_directory_at_the_cache_path(tmp_path):
    from auto_tune.modules.dataset_snapshot.cache_guard import (
        DerivedCacheError,
        purge_derived_dataset_caches,
    )

    root = tmp_path / "data"
    (root / "labels" / "train.cache").mkdir(parents=True)
    with pytest.raises(DerivedCacheError):
        purge_derived_dataset_caches([root])
    assert (root / "labels" / "train.cache").is_dir()


def test_guard_rejects_a_linked_dataset_root(tmp_path):
    from auto_tune.modules.dataset_snapshot.cache_guard import (
        DerivedCacheError,
        purge_derived_dataset_caches,
    )

    real = tmp_path / "real"
    (real / "labels").mkdir(parents=True)
    (real / "labels" / "train.cache").write_bytes(b"x")
    link = tmp_path / "root_link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable on this host")

    with pytest.raises(DerivedCacheError):
        purge_derived_dataset_caches([link])
    assert (real / "labels" / "train.cache").read_bytes() == b"x"


def test_loop_falls_back_only_to_a_manifest_snapshot(tmp_path):
    from auto_tune.modules.agent_engine.loop import (
        _controlled_dataset_cache_roots,
    )

    snap, _binding = _snapshot_and_subset(tmp_path)
    assert _controlled_dataset_cache_roots(
        None, None, str(snap.data_yaml_path)) == [Path(snap.snapshot_path)]

    plain = tmp_path / "plain"
    plain.mkdir()
    plain_yaml = plain / "data.yaml"
    plain_yaml.write_text("path: .\ntrain: images\n", encoding="utf-8")
    assert _controlled_dataset_cache_roots(
        None, None, str(plain_yaml)) == []


def _frozen_study(root: Path):
    return SimpleNamespace(
        study_id="study",
        snapshot_binding=SimpleNamespace(snapshot_path=str(root)),
        train_subset=None,
    )


def _prepared_attempt():
    return SimpleNamespace(
        phase="PREPARED", trial_id="trial-1", run_relpath="study/trial-1",
        effective_params={}, command=[], args_sha256="")


def test_hpo_prepared_attempt_purges_caches_before_launch(tmp_path):
    """Both a fresh trial and a resume enter ``_drive_attempt(PREPARED)``."""
    from auto_tune.modules.hpo.execution import HpoRunner

    root = tmp_path / "snapshot"
    (root / "labels").mkdir(parents=True)
    (root / "labels" / "train.cache").write_bytes(b"tampered")
    (root / "labels" / "val.cache").write_bytes(b"tampered")

    runner = object.__new__(HpoRunner)
    runner._service = SimpleNamespace(validate_binding=lambda *a, **k: None)
    runner._check_execution_environment = lambda record: None
    launched = []
    runner._launch_new = lambda *a: launched.append(True) or "LAUNCHED"

    result = HpoRunner._drive_attempt(
        runner, object(), _frozen_study(root), _prepared_attempt(), None)

    assert result == "LAUNCHED" and launched == [True]
    assert not (root / "labels" / "train.cache").exists()
    assert not (root / "labels" / "val.cache").exists()


def test_hpo_prepared_attempt_blocks_when_cache_cannot_be_rebuilt(tmp_path):
    from auto_tune.modules.hpo.execution import HpoRunner

    root = tmp_path / "snapshot"
    (root / "labels" / "train.cache").mkdir(parents=True)  # not a file

    runner = object.__new__(HpoRunner)
    runner._service = SimpleNamespace(validate_binding=lambda *a, **k: None)
    runner._check_execution_environment = lambda record: None
    blocked = []
    runner._launch_new = lambda *a: pytest.fail("must not launch")
    runner._blocked = lambda record, attempt, code, message: (
        blocked.append(code) or "BLOCKED")

    result = HpoRunner._drive_attempt(
        runner, object(), _frozen_study(root), _prepared_attempt(), None)

    assert result == "BLOCKED"
    assert blocked == ["HPO_BINDING_MISMATCH"]


class _FakeStdout:
    async def readline(self):
        return b""


class _FakeProc:
    pid = 424242

    def __init__(self):
        self.stdout = _FakeStdout()
        self.returncode = 0

    async def wait(self):
        return 0


def _controller(tmp_path, cache_roots):
    from auto_tune.modules.run_state.events import EventBroker
    from auto_tune.modules.run_state.manager import RunManager
    from auto_tune.modules.run_state.manual_controller import ManualRunController
    from auto_tune.modules.run_state.service import new_run_state

    run_state = new_run_state("manual", run_name="train1")
    broker = EventBroker(run_state.run_id)
    manager = RunManager()
    controller = ManualRunController(
        run_state=run_state,
        state_file=str(tmp_path / "training_running.json"),
        cmd=["python", "-c", "pass"],
        params={"batch": 1, "imgsz": 64},
        train_name="train1",
        train_dir=str(tmp_path),
        data_yaml=str(tmp_path / "data.yaml"),
        model="yolov8n.pt",
        epochs=1,
        log_path=str(tmp_path / "training.log"),
        finalize_cb=None,
        broker=broker,
        manager=manager,
        cache_roots=cache_roots,
    )
    manager.register(controller)
    return controller


def test_manual_controller_purges_caches_before_spawning(tmp_path, monkeypatch):
    """Ordinary, formal, and same-condition training all use this controller."""
    from auto_tune.modules.run_state import manual_controller as mc

    root = tmp_path / "snapshot"
    (root / "labels").mkdir(parents=True)
    cache = root / "labels" / "train.cache"
    cache.write_bytes(b"tampered")
    seen = {}

    async def fake_spawn(*cmd):
        seen["cache_exists"] = cache.exists()
        return _FakeProc()

    monkeypatch.setattr(mc, "spawn_training_process", fake_spawn)
    controller = _controller(tmp_path, [root])
    asyncio.run(controller._run())

    assert seen["cache_exists"] is False


def test_manual_controller_refuses_before_spawning_on_bad_cache(tmp_path, monkeypatch):
    from auto_tune.modules.run_state import manual_controller as mc
    from auto_tune.modules.run_state.service import read_run_state

    root = tmp_path / "snapshot"
    (root / "labels" / "train.cache").mkdir(parents=True)
    spawned = []

    async def fake_spawn(*cmd):
        spawned.append(True)
        return _FakeProc()

    monkeypatch.setattr(mc, "spawn_training_process", fake_spawn)
    controller = _controller(tmp_path, [root])
    asyncio.run(controller._run())

    assert spawned == []
    state = read_run_state(str(tmp_path / "training_running.json"),
                           run_kind="manual")
    assert state.status == "failed"
