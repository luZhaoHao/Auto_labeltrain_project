"""HPO train-only exploration subset: deterministic, class-covering, traceable."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from auto_tune.modules.dataset_snapshot.service import create_dataset_snapshot
from auto_tune.modules.hpo.models import HpoError
from auto_tune.modules.hpo.subset import build_train_subset, validate_train_subset


def _image(path: Path, mark=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(mark % 256, 20, 30)).save(path, format="PNG")


def _label(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")


def _make_snapshot(root: Path, train_labels, val_labels, names) -> object:
    """Build a presplit source and publish an immutable snapshot."""
    source = root / "source"
    snap_root = root / "snapshots"
    for idx, rows in enumerate(train_labels):
        _image(source / "images" / "train" / f"t{idx:02d}.png", mark=idx)
        if rows is not None:
            _label(source / "labels" / "train" / f"t{idx:02d}.txt", rows)
    for idx, rows in enumerate(val_labels):
        _image(source / "images" / "val" / f"v{idx:02d}.png", mark=idx)
        if rows is not None:
            _label(source / "labels" / "val" / f"v{idx:02d}.txt", rows)
    return create_dataset_snapshot(source, snap_root, 0.5, 42, names)


def _hash_tree(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file()
    }


def test_ratio_100_means_no_subset(tmp_path):
    snap = _make_snapshot(tmp_path, [["0 0.5 0.5 0.2 0.2"]] * 3,
                          [["0 0.5 0.5 0.2 0.2"]], {0: "OK"})
    assert build_train_subset(snap, 100, 42, subset_root=tmp_path / "subsets",
                             study_id="hpo_" + "a" * 32) is None


def test_subset_is_deterministic_and_covers_every_train_class(tmp_path):
    train = [["0 0.5 0.5 0.2 0.2"]] * 8 + [["1 0.5 0.5 0.2 0.2"]] * 2
    snap = _make_snapshot(tmp_path, train, [["0 0.5 0.5 0.2 0.2"]],
                          {0: "OK", 1: "CQ"})
    study_id = "hpo_" + "b" * 32
    first = build_train_subset(snap, 30, 42, subset_root=tmp_path / "subsets",
                              study_id=study_id)
    second = build_train_subset(snap, 30, 42, subset_root=tmp_path / "subsets",
                               study_id=study_id)

    assert first.subset_id == second.subset_id
    assert first.selected_count == 3
    assert first.train_total == 10
    assert first.ratio_percent == 30
    assert set(first.class_coverage) == {"0", "1"}
    assert first.class_coverage["1"] >= 1

    manifest = json.loads((Path(first.subset_path) / "subset.json").read_text(encoding="utf-8"))
    assert manifest["algorithm"] == "class-cover-then-seeded-fill-v1"
    assert manifest["source_snapshot_id"] == snap.snapshot_id
    assert manifest["selected_count"] == 3
    assert manifest["ratio_percent"] == 30
    selected = manifest["selected"]
    assert len(selected) == 3
    assert any(1 in sample["classes"] for sample in selected)

    data_yaml = (Path(first.subset_path) / "data.yaml").read_text(encoding="utf-8")
    assert "images/train" in data_yaml
    assert str(Path(snap.snapshot_path) / "images" / "val") in data_yaml


def test_rounding_uses_nearest_integer_and_never_zero(tmp_path):
    train = [["0 0.5 0.5 0.2 0.2"]] * 10
    snap = _make_snapshot(tmp_path, train, [["0 0.5 0.5 0.2 0.2"]], {0: "OK"})
    study_id = "hpo_" + "c" * 32
    ten = build_train_subset(snap, 10, 42, subset_root=tmp_path / "subsets",
                            study_id=study_id)
    assert ten.selected_count == 1
    # A different study namespace gets its own deterministic copy.
    thirty = build_train_subset(snap, 34, 42, subset_root=tmp_path / "subsets",
                               study_id="hpo_" + "d" * 32)
    assert thirty.selected_count == 3


def test_rare_train_class_is_never_dropped(tmp_path):
    train = [["0 0.5 0.5 0.2 0.2"]] * 19 + [["1 0.5 0.5 0.2 0.2"]]
    snap = _make_snapshot(tmp_path, train, [["0 0.5 0.5 0.2 0.2"]],
                          {0: "OK", 1: "CQ"})
    subset = build_train_subset(snap, 10, 42, subset_root=tmp_path / "subsets",
                               study_id="hpo_" + "e" * 32)
    manifest = json.loads((Path(subset.subset_path) / "subset.json").read_text(encoding="utf-8"))
    assert subset.selected_count == 2
    assert any(sample["snapshot_image"].endswith("t19.png") for sample in manifest["selected"])
    assert any(1 in sample["classes"] for sample in manifest["selected"])


def test_class_only_in_val_is_refused_instead_of_silently_dropped(tmp_path):
    snap = _make_snapshot(
        tmp_path,
        [["0 0.5 0.5 0.2 0.2"], ["1 0.5 0.5 0.2 0.2"]],
        [["2 0.5 0.5 0.2 0.2"]],
        {0: "OK", 1: "CQ", 2: "BD"},
    )
    with pytest.raises(HpoError) as excinfo:
        build_train_subset(snap, 50, 42, subset_root=tmp_path / "subsets",
                           study_id="hpo_" + "f" * 32)
    assert excinfo.value.code == "HPO_SUBSET_CLASS_NOT_IN_TRAIN"


def test_target_too_small_for_class_coverage_is_refused(tmp_path):
    train = ([["0 0.5 0.5 0.2 0.2"]] * 18 + [["1 0.5 0.5 0.2 0.2"]]
             + [["2 0.5 0.5 0.2 0.2"]])
    snap = _make_snapshot(tmp_path, train, [["0 0.5 0.5 0.2 0.2"]],
                          {0: "OK", 1: "CQ", 2: "BD"})
    with pytest.raises(HpoError) as excinfo:
        build_train_subset(snap, 10, 42, subset_root=tmp_path / "subsets",
                           study_id="hpo_" + "1" * 32)
    assert excinfo.value.code == "HPO_SUBSET_TOO_SMALL_FOR_CLASS_COVERAGE"


def test_source_and_snapshot_are_never_modified(tmp_path):
    snap = _make_snapshot(tmp_path, [["0 0.5 0.5 0.2 0.2"]] * 5,
                          [["0 0.5 0.5 0.2 0.2"]], {0: "OK"})
    source = tmp_path / "source"
    snap_before = _hash_tree(Path(snap.snapshot_path))
    source_before = _hash_tree(source)
    build_train_subset(snap, 50, 42, subset_root=tmp_path / "subsets",
                       study_id="hpo_" + "2" * 32)
    assert _hash_tree(Path(snap.snapshot_path)) == snap_before
    assert _hash_tree(source) == source_before


def _subset(tmp_path, count=4, study_char="9"):
    snap = _make_snapshot(
        tmp_path, [["0 0.5 0.5 0.2 0.2"]] * count,
        [["0 0.5 0.5 0.2 0.2"]], {0: "OK"})
    binding = build_train_subset(
        snap, 50, 42, subset_root=tmp_path / "subsets",
        study_id="hpo_" + study_char * 32)
    return snap, binding


def test_validate_rejects_a_rewritten_data_yaml(tmp_path):
    snap, binding = _subset(tmp_path)
    yaml_path = Path(binding.data_yaml_path)
    original = yaml_path.read_bytes()
    try:
        yaml_path.write_text(
            "path: /wrong\ntrain: /wrong/train\nval: /wrong/val\n"
            "nc: 1\nnames: {0: WRONG}\n", encoding="utf-8")
        with pytest.raises(HpoError) as excinfo:
            validate_train_subset(binding)
        assert excinfo.value.code == "HPO_BINDING_MISMATCH"
    finally:
        yaml_path.write_bytes(original)
    validate_train_subset(binding)


def test_validate_rejects_same_size_label_content_change(tmp_path):
    snap, binding = _subset(tmp_path)
    label = next((Path(binding.subset_path) / "labels" / "train").glob("*.txt"))
    original = label.read_bytes()
    label.write_bytes(original.replace(b"0.5", b"0.9"))
    assert label.stat().st_size == len(original)
    try:
        with pytest.raises(HpoError) as excinfo:
            validate_train_subset(binding)
        assert excinfo.value.code == "HPO_BINDING_MISMATCH"
        # Metadata-only checks (sampling time) stay cheap; the content digest is
        # verified at the actual launch boundary.
        validate_train_subset(binding, verify_content=False)
    finally:
        label.write_bytes(original)
    validate_train_subset(binding)
    # Labels are copies: the published snapshot was never mutated.
    snapshot_label = next(
        (Path(snap.snapshot_path) / "labels" / "train").glob("*.txt"))
    assert snapshot_label.read_bytes() == original


def test_validate_rejects_same_size_image_content_change(tmp_path):
    snap, binding = _subset(tmp_path)
    image = next((Path(binding.subset_path) / "images" / "train").glob("*.png"))
    original = image.read_bytes()
    mutated = bytearray(original)
    mutated[-1] ^= 0x01
    image.write_bytes(bytes(mutated))
    assert image.stat().st_size == len(original)
    try:
        with pytest.raises(HpoError) as excinfo:
            validate_train_subset(binding)
        assert excinfo.value.code == "HPO_BINDING_MISMATCH"
    finally:
        image.write_bytes(original)
    validate_train_subset(binding)


def test_validate_rejects_missing_sample_and_extra_file(tmp_path):
    snap, binding = _subset(tmp_path)
    image = next((Path(binding.subset_path) / "images" / "train").glob("*.png"))
    original = image.read_bytes()
    image.unlink()
    with pytest.raises(HpoError):
        validate_train_subset(binding)
    image.write_bytes(original)

    extra = Path(binding.subset_path) / "images" / "train" / "extra.png"
    extra.write_bytes(original)
    try:
        with pytest.raises(HpoError):
            validate_train_subset(binding)
    finally:
        extra.unlink()
    validate_train_subset(binding)


def test_validate_rejects_link_replacement(tmp_path):
    snap, binding = _subset(tmp_path)
    image = next((Path(binding.subset_path) / "images" / "train").glob("*.png"))
    original = image.read_bytes()
    target = tmp_path / "outside.png"
    target.write_bytes(original)
    image.unlink()
    try:
        os.symlink(target, image)
    except (OSError, NotImplementedError):
        image.write_bytes(original)
        pytest.skip("symlink creation is unavailable on this host")
    try:
        with pytest.raises(HpoError):
            validate_train_subset(binding)
    finally:
        image.unlink()
        image.write_bytes(original)
    validate_train_subset(binding)


def test_validate_rejects_manifest_tamper(tmp_path):
    snap, binding = _subset(tmp_path)
    manifest_path = Path(binding.subset_path) / "subset.json"
    original = manifest_path.read_bytes()
    payload = json.loads(original.decode("utf-8"))
    payload["selected_count"] = payload["selected_count"] + 1
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        with pytest.raises(HpoError) as excinfo:
            validate_train_subset(binding)
        assert excinfo.value.code in ("HPO_SUBSET_INVALID",
                                      "HPO_BINDING_MISMATCH")
    finally:
        manifest_path.write_bytes(original)


def test_legacy_binding_without_source_facts_is_refused_not_defaulted(tmp_path):
    """An old binding that cannot prove its source is refused explicitly."""
    from auto_tune.modules.hpo.subset import _manifest_digest

    snap, binding = _subset(tmp_path)
    manifest_path = Path(binding.subset_path) / "subset.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.pop("source_snapshot_path", None)
    payload.pop("source_data_yaml_path", None)
    payload["manifest_digest"] = _manifest_digest(payload)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    legacy = binding.model_copy(update={
        "manifest_digest": payload["manifest_digest"],
        "source_snapshot_path": None,
        "source_data_yaml_path": None,
    })
    with pytest.raises(HpoError) as excinfo:
        validate_train_subset(legacy)
    assert excinfo.value.code == "HPO_BINDING_MISMATCH"
    # Callers that hold the study SnapshotBinding can still verify it explicitly.
    validate_train_subset(
        legacy, snapshot_path=snap.snapshot_path,
        source_data_yaml_path=snap.data_yaml_path)


def test_corrupted_existing_subset_is_not_overwritten(tmp_path):
    train = [["0 0.5 0.5 0.2 0.2"]] * 5
    snap = _make_snapshot(tmp_path, train, [["0 0.5 0.5 0.2 0.2"]], {0: "OK"})
    study_id = "hpo_" + "3" * 32
    binding = build_train_subset(snap, 50, 42, subset_root=tmp_path / "subsets",
                                 study_id=study_id)
    manifest_path = Path(binding.subset_path) / "subset.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["subset_id"] = "0" * 64
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(HpoError) as excinfo:
        build_train_subset(snap, 50, 42, subset_root=tmp_path / "subsets",
                           study_id=study_id)
    assert excinfo.value.code == "HPO_SUBSET_INVALID"
