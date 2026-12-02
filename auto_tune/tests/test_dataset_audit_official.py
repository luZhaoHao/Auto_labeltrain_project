"""Differential tests: our read-only audit must match ultralytics 8.3.253.

The locked ``verify_image_label`` can rewrite a damaged JPEG in place, so the
official function is only ever run on disposable copies. Our audit is run on a
separate copy whose bytes and mtime are checked afterwards.
"""

import hashlib
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from ultralytics.data.utils import verify_image_label

from auto_tune.modules.dataset_audit import audit_image_label, scan_dataset_audit


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_image(path: Path, size=(64, 64), fmt="PNG"):
    Image.new("RGB", size, color=(20, 120, 220)).save(path, fmt)


def _write_label(path: Path, rows):
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")


def _official_accepts(image: Path, label: Path, num_classes=4) -> bool:
    args = (str(image), str(label), "", False, num_classes, 0, 2, False)
    result = verify_image_label(args)
    return result[8] == 0


def _our_audit(image: Path, label: Path, num_classes=4):
    return audit_image_label(image, label, num_classes)


CASES = {
    "valid": ["0 0.5 0.5 0.2 0.2", "1 0.25 0.75 0.1 0.1"],
    "missing_label": None,
    "empty_label": [],
    "center_above": ["0 0.5 1.019792 0.2 0.2"],
    "center_below": ["0 0.5 1.011979 0.2 0.2"],
    "boundary_max": ["0 0.5 1.01 0.2 0.2"],
    "just_above_max": ["0 0.5 1.010001 0.2 0.2"],
    "boundary_min": ["0 0.5 -0.01 0.2 0.2"],
    "just_below_min": ["0 0.5 -0.010001 0.2 0.2"],
    "six_columns": ["0 0.5 0.5 0.2 0.2 1"],
    "segment_seven_columns": ["0 0.4 0.4 0.6 0.4 0.6 0.6"],
    "segment_out_of_bounds": ["0 0.4 0.4 1.02 0.4 0.6 0.6"],
    "duplicate_rows": ["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2", "1 0.2 0.2 0.1 0.1"],
    "ragged_columns": ["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2 1"],
    "zero_size_box": ["0 0.5 0.5 0 0"],
    "class_last_allowed": ["3 0.5 0.5 0.2 0.2"],
    "class_equal_num": ["4 0.5 0.5 0.2 0.2"],
    "class_float_in_range": ["0.5 0.5 0.5 0.2 0.2"],
    "non_numeric": ["x 0.5 0.5 0.2 0.2"],
    "nan_coordinate": ["0 nan 0.5 0.2 0.2"],
    "whitespace_middle_line": ["0 0.5 0.5 0.2 0.2", "   ", "1 0.2 0.2 0.1 0.1"],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_audit_matches_locked_ultralytics(tmp_path, case):
    source = tmp_path / "source"
    source.mkdir()
    image = source / "a.png"
    _write_image(image)
    label = source / "a.txt"
    rows = CASES[case]
    if rows is not None:
        _write_label(label, rows)
    before = _sha(image)

    official_copy = tmp_path / "official"
    official_copy.mkdir()
    shutil.copy2(image, official_copy / "a.png")
    if label.exists():
        shutil.copy2(label, official_copy / "a.txt")
    official = _official_accepts(official_copy / "a.png", official_copy / "a.txt")

    audit = _our_audit(image, label)
    assert audit.ok is official, (case, audit)
    assert _sha(image) == before


def test_audit_does_not_rewrite_jpeg_that_official_repairs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    image = source / "a.jpg"
    _write_image(image, fmt="JPEG")
    raw = image.read_bytes()
    assert raw.endswith(b"\xff\xd9")
    image.write_bytes(raw + b"trailing-bytes")  # tail is not EOI but pixels are complete
    _write_label(source / "a.txt", ["0 0.5 0.5 0.2 0.2"])
    before = image.read_bytes()
    stat_before = image.stat()

    official_dir = tmp_path / "official"
    official_dir.mkdir()
    shutil.copy2(image, official_dir / "a.jpg")
    shutil.copy2(source / "a.txt", official_dir / "a.txt")
    assert _official_accepts(official_dir / "a.jpg", official_dir / "a.txt") is True
    # The official repair really did write to its disposable copy.
    assert official_dir.joinpath("a.jpg").read_bytes() != before

    audit = _our_audit(image, source / "a.txt")
    assert audit.ok is True
    assert image.read_bytes() == before
    assert image.stat().st_mtime_ns == stat_before.st_mtime_ns


def test_truncated_jpeg_rejected_like_official(tmp_path):
    image = tmp_path / "a.jpg"
    _write_image(image, fmt="JPEG")
    image.write_bytes(image.read_bytes()[:-2])
    label = tmp_path / "a.txt"
    _write_label(label, ["0 0.5 0.5 0.2 0.2"])
    assert _official_accepts(image, label) is False
    assert _our_audit(image, label).ok is False


@pytest.mark.parametrize("size,accepted", [((9, 9), False), ((10, 9), False), ((10, 10), True)])
def test_image_size_boundary_matches_official(tmp_path, size, accepted):
    source = tmp_path
    image = source / f"img_{size[0]}x{size[1]}.png"
    _write_image(image, size=size)
    label = source / "img.txt"
    _write_label(label, ["0 0.5 0.5 0.2 0.2"])
    assert _official_accepts(image, label) is accepted
    assert _our_audit(image, label).ok is accepted


def test_non_utf8_label_excluded(tmp_path):
    image = tmp_path / "a.png"
    _write_image(image)
    label = tmp_path / "a.txt"
    label.write_bytes(b"0 0.5 0.5 0.2 0.2\n\xff\xfe")
    assert _official_accepts(image, label) is False
    assert _our_audit(image, label).ok is False


def test_corrupt_image_excluded(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"not an image")
    label = tmp_path / "a.txt"
    _write_label(label, ["0 0.5 0.5 0.2 0.2"])
    assert _official_accepts(image, label) is False
    assert _our_audit(image, label).ok is False


def test_reason_reports_line_for_known_white_dataset_centres(tmp_path):
    image = tmp_path / "a.png"
    _write_image(image)
    label = tmp_path / "a.txt"
    _write_label(label, ["0 0.5 0.5 0.2 0.2", "1 0.5 1.019792 0.2 0.2", "2 0.5 1.011979 0.2 0.2"])
    audit = _our_audit(image, label)
    assert audit.ok is False
    assert audit.reason_code == "LABEL_COORDINATE_OUT_OF_RANGE"
    assert audit.line == 2


def test_duplicate_rows_are_reported_not_rejected(tmp_path):
    image = tmp_path / "a.png"
    _write_image(image)
    label = tmp_path / "a.txt"
    _write_label(label, ["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2"])
    audit = _our_audit(image, label)
    assert audit.ok is True
    assert audit.duplicate_rows == 2


def test_scan_dataset_audit_counts_unique_images(tmp_path):
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)

    for split, name, rows in [
        ("train", "good", ["0 0.5 0.5 0.2 0.2"]),
        ("train", "bad1", ["0 0.5 1.019792 0.2 0.2", "0 0.5 1.011979 0.2 0.2"]),
        ("val", "bad2", ["4 0.5 0.5 0.2 0.2"]),
        ("val", "background", []),
    ]:
        _write_image(root / "images" / split / f"{name}.png")
        _write_label(root / "labels" / split / f"{name}.txt", rows)
    _write_image(root / "images" / "val" / "no_label.png")

    audit = scan_dataset_audit(root, {0: "OK", 1: "CQ", 2: "BD", 3: "NG"})
    assert audit.layout == "presplit"
    assert audit.total_images == 5
    assert audit.skipped_images == 2
    assert audit.usable_images == 3
    assert audit.background_images == 2
    bad = {s.relative_image for s in audit.samples if not s.ok}
    assert bad == {"images/train/bad1.png", "images/val/bad2.png"}
    assert audit.summary()["skipped_images"] == 2
