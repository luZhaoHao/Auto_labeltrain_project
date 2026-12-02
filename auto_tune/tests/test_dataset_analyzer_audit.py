"""Module A must use the same official audit as snapshot/training."""

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from auto_tune.modules.dataset_analyzer.analyzer import analyze_dataset
from auto_tune.ui.components.dataset_panel import format_dataset_summary


def _image(path: Path, size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(40, 80, 120)).save(path, format="PNG")


def _label(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")


def _build_presplit(root: Path):
    layout = [
        ("images/train/good1.png", "labels/train/good1.txt", ["0 0.5 0.5 0.2 0.2", "1 0.3 0.3 0.1 0.1"]),
        ("images/train/good2.png", "labels/train/good2.txt", ["0 0.4 0.4 0.3 0.3"]),
        ("images/train/empty.png", "labels/train/empty.txt", []),
        ("images/train/missing.png", None, None),
        ("images/train/bad_center.png", "labels/train/bad_center.txt", ["0 0.5 1.019792 0.2 0.2"]),
        ("images/val/bad_class.png", "labels/val/bad_class.txt", ["9 0.5 0.5 0.2 0.2"]),
    ]
    for img_rel, lbl_rel, rows in layout:
        _image(root / img_rel)
        if lbl_rel:
            _label(root / lbl_rel, rows)


def _cfg():
    return {
        "blur_threshold": 100.0,
        "img_width": 64,
        "img_height": 64,
        "quality_sample_size": 20,
        "cluster_sample_size": 20,
        "dbscan_min_samples": 2,
    }


def test_analysis_counts_match_official_audit_and_skip_details(tmp_path):
    _build_presplit(tmp_path)
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK", 1: "CQ"}}, _cfg())

    assert "error" not in result
    assert result["total_images"] == 4
    assert result["label_coverage"] == {
        "total_images": 4,
        "with_labels": 2,
        "empty_labels": 1,
        "without_labels": 1,
        "label_rate": 0.5,
    }
    assert result["total_annotations"] == 3
    assert result["label_audit"]["total_images"] == 6
    assert result["label_audit"]["usable_images"] == 4
    assert result["label_audit"]["skipped_images"] == 2
    assert result["label_audit"]["background_images"] == 2
    skipped = {item["image"] for item in result["label_audit_skipped"]}
    assert skipped == {"images/train/bad_center.png", "images/val/bad_class.png"}


def test_invalid_class_is_not_counted_in_class_distribution(tmp_path):
    _build_presplit(tmp_path)
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK", 1: "CQ"}}, _cfg())
    # Class 9 exists only on an image the official audit skips.
    distribution = result["class_distribution"]
    assert set(distribution) == {"OK", "CQ"}
    assert distribution["OK"]["count"] == 2
    assert distribution["CQ"]["count"] == 1


def test_all_images_invalid_blocks_analysis(tmp_path):
    _image(tmp_path / "a.png")
    _label(tmp_path / "a.txt", ["0 0.5 1.5 0.2 0.2"])
    _image(tmp_path / "b.png")
    _label(tmp_path / "b.txt", ["0 0.5 1.019792 0.2 0.2"])
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK"}}, _cfg())
    assert result["error_code"] == "DATASET_NO_USABLE_IMAGES"
    assert "error" in result
    assert "summary" not in result
    assert result["label_audit"]["usable_images"] == 0
    assert result["total_images"] == 0


def test_no_images_returns_audit_summary(tmp_path):
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK"}}, _cfg())
    assert result["error_code"] == "DATASET_NO_IMAGES"
    assert "图片" in result["error"]
    assert result["label_audit"]["total_images"] == 0


def test_analysis_never_modifies_source(tmp_path):
    _build_presplit(tmp_path)
    before = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("*") if p.is_file()
    }
    analyze_dataset(str(tmp_path), {"names": {0: "OK", 1: "CQ"}}, _cfg())
    after = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("*") if p.is_file()
    }
    assert before == after


def test_duplicate_rows_counted_once_like_training(tmp_path):
    _image(tmp_path / "a.png")
    _label(tmp_path / "a.txt", ["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2"])
    _image(tmp_path / "b.png")
    _label(tmp_path / "b.txt", ["0 0.4 0.4 0.1 0.1"])
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK"}}, _cfg())
    assert result["total_annotations"] == 2
    assert result["label_audit"]["duplicate_rows"] == 1


def test_numeric_formatting_duplicates_match_official_effective_targets(tmp_path):
    """0.5 vs 0.500 is one float32 target in the locked official loader."""
    _image(tmp_path / "a.png")
    _label(tmp_path / "a.txt", ["0 0.5 0.5 0.2 0.2", "0 0.500 0.500 0.200 0.200"])
    _image(tmp_path / "b.png")
    _label(tmp_path / "b.txt", ["0 0.4 0.4 0.1 0.1"])
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK"}}, _cfg())
    assert result["total_images"] == 2
    assert result["total_annotations"] == 2
    assert result["label_audit"]["duplicate_rows"] == 1
    assert result["class_distribution"]["OK"]["count"] == 2


def test_zero_size_box_is_officially_valid_and_kept(tmp_path):
    _image(tmp_path / "a.png")
    _label(tmp_path / "a.txt", ["0 0.5 0.5 0 0"])
    _image(tmp_path / "b.png")
    _label(tmp_path / "b.txt", ["0 0.4 0.4 0.1 0.1"])
    result = analyze_dataset(str(tmp_path), {"names": {0: "OK"}}, _cfg())
    assert "error" not in result
    assert result["total_images"] == 2
    assert result["total_annotations"] == 2


def test_format_dataset_summary_carries_audit_and_never_requires_summary():
    summary = format_dataset_summary({
        "error": "No images found",
        "error_code": "DATASET_NO_USABLE_IMAGES",
        "label_audit": {"total_images": 3, "usable_images": 0, "skipped_images": 3},
    })
    assert summary["error"] == "No images found"
    assert summary["label_audit"]["skipped_images"] == 3
    assert "summary" not in summary

    ok = format_dataset_summary({
        "total_images": 2,
        "summary": {"dataset_quality_score": 0.9, "key_issues": []},
        "label_audit": {"total_images": 3, "usable_images": 2, "skipped_images": 1},
    })
    assert ok["label_audit"]["skipped_images"] == 1
