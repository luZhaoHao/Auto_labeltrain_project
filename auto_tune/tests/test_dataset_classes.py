"""data.yaml / classes.txt resolution and its wiring into analysis + snapshot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from auto_tune.modules.dataset_classes import (
    DatasetClassError,
    resolve_dataset_class_source,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset(root: Path, *, classes: str | None = None, data_yaml: str | None = None):
    (root / "images" / "train").mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(
            root / "images" / "train" / name, format="PNG")
    (root / "labels" / "train").mkdir(parents=True)
    if classes is not None:
        (root / "classes.txt").write_text(classes, encoding="utf-8")
    if data_yaml is not None:
        (root / "data.yaml").write_text(data_yaml, encoding="utf-8")
    return root


def test_classes_txt_lines_are_class_ids(tmp_path):
    root = _dataset(tmp_path / "ds", classes="cat\ndog\nbackground\n")

    resolved = resolve_dataset_class_source(root)

    assert resolved.source_kind == "classes.txt"
    assert resolved.class_names == {0: "cat", 1: "dog", 2: "background"}
    assert resolved.data_yaml["names"] == resolved.class_names
    assert resolved.classes_txt_path == root / "classes.txt"


def test_a_blank_line_is_rejected_instead_of_renumbering(tmp_path):
    root = _dataset(tmp_path / "ds", classes="cat\n\ndog\n")

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_EMPTY"
    assert "第 2 行" in excinfo.value.message


def test_an_empty_classes_file_is_rejected(tmp_path):
    root = _dataset(tmp_path / "ds", classes="")

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_EMPTY"


def test_invalid_utf8_is_reported_as_an_encoding_error(tmp_path):
    root = _dataset(tmp_path / "ds")
    (root / "classes.txt").write_bytes(b"cat\n\xff\xfe\n")

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_ENCODING"


@pytest.mark.parametrize("names,nc", [
    ("[cat, dog]", "3"),
    ("[cat, dog]", "true"),
    ("{0: cat, 2: dog}", "2"),
])
def test_illegal_class_ids_or_counts_are_rejected(tmp_path, names, nc):
    root = _dataset(tmp_path / "ds", data_yaml=f"names: {names}\nnc: {nc}\n")

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_INVALID"


@pytest.mark.parametrize("names", [
    "{0.5: OK}",
    "{1.0: OK}",
    "{true: OK}",
    "{.inf: OK}",
    "{.nan: OK}",
    '{"1.0": OK}',
    '{"+1": OK}',
    '{" 1": OK}',
    '{"1 ": OK}',
    '{"0x1": OK}',
])
def test_class_ids_are_never_truncated_or_coerced(tmp_path, names):
    """``int(0.5)`` silently becoming id 0 was a real defect: only a real
    integer or a plain decimal digit string may name a class id."""
    root = _dataset(tmp_path / "ds", data_yaml=f"names: {names}\n")

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_INVALID"


@pytest.mark.parametrize("data_yaml", [
    "names: {0: cat, 0: dog}\n",
    "names: [cat, dog]\nnames: [bird, fish]\n",
    "names: {0: cat}\nnc: 1\nnc: 2\n",
])
def test_duplicate_yaml_keys_are_rejected_not_silently_overwritten(
        tmp_path, data_yaml):
    root = _dataset(tmp_path / "ds", data_yaml=data_yaml)

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_INVALID"


def test_plain_decimal_string_ids_are_accepted(tmp_path):
    root = _dataset(tmp_path / "ds", data_yaml='names: {"0": cat, "1": dog}\n')

    resolved = resolve_dataset_class_source(root)

    assert resolved.class_names == {0: "cat", 1: "dog"}


def test_data_yaml_is_used_when_both_sources_agree(tmp_path):
    root = _dataset(
        tmp_path / "ds",
        classes="cat\ndog\n",
        data_yaml="names: [cat, dog]\nnc: 2\n",
    )

    resolved = resolve_dataset_class_source(root)

    assert resolved.source_kind == "data.yaml"
    assert resolved.class_names == {0: "cat", 1: "dog"}


def test_conflicting_definitions_are_refused_explicitly(tmp_path):
    root = _dataset(
        tmp_path / "ds",
        classes="cat\nbird\n",
        data_yaml="names: [cat, dog]\nnc: 2\n",
    )

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_CONFLICT"
    assert "classes.txt" in excinfo.value.message
    assert "data.yaml" in excinfo.value.message


def test_a_missing_class_source_is_reported(tmp_path):
    root = _dataset(tmp_path / "ds")

    with pytest.raises(DatasetClassError) as excinfo:
        resolve_dataset_class_source(root)

    assert excinfo.value.code == "DATASET_CLASSES_MISSING"


def test_resolution_never_writes_to_the_source_directory(tmp_path):
    root = _dataset(tmp_path / "ds", classes="cat\ndog\n")
    before = _sha(root / "classes.txt")

    resolve_dataset_class_source(root)

    assert _sha(root / "classes.txt") == before
    assert not (root / "data.yaml").exists()


# ── the analyze / split API use the same resolution ─────────────────────────


def _client(monkeypatch, tmp_path):
    from auto_tune.ui import app as app_mod

    log_dir = tmp_path / "log"
    log_dir.mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_mod, "LATEST_DATASET_PATH", log_dir / "latest_dataset.json")
    monkeypatch.setattr(app_mod, "DATASET_SNAPSHOT_ROOT", log_dir / "dataset_snapshots")
    monkeypatch.setitem(app_mod.APP_CONFIG, "input_safety", {"allowed_roots": []})
    return TestClient(app_mod.app), app_mod


def _capture_analyzer(monkeypatch):
    import auto_tune.modules.dataset_analyzer.analyzer as analyzer_mod

    seen = {}

    def fake_analyze(dataset_dir, data_yaml, config):
        seen["dataset_dir"] = dataset_dir
        seen["data_yaml"] = data_yaml
        return {"status": "ok", "quality_score": 0.5}

    monkeypatch.setattr(analyzer_mod, "analyze_dataset", fake_analyze)
    return seen


def test_analysis_reads_classes_txt_and_registers_its_source(monkeypatch, tmp_path):
    root = _dataset(tmp_path / "ds", classes="cat\ndog\n")
    client, app_mod = _client(monkeypatch, tmp_path)
    seen = _capture_analyzer(monkeypatch)
    monkeypatch.setattr(app_mod, "format_dataset_summary", lambda result: {})

    resp = client.post("/api/dataset/analyze-folder", json={"path": str(root)})

    assert resp.status_code == 200, resp.text
    assert resp.json()["class_source"]["source_kind"] == "classes.txt"
    assert seen["data_yaml"]["names"] == {0: "cat", 1: "dog"}
    latest = json.loads(app_mod.LATEST_DATASET_PATH.read_text(encoding="utf-8"))
    assert latest["class_source"] == "classes.txt"
    assert latest["class_count"] == 2
    assert latest["classes_txt_path"].endswith("classes.txt")


def test_analysis_refuses_a_conflict_before_any_report_or_registration(
        monkeypatch, tmp_path):
    root = _dataset(
        tmp_path / "ds",
        classes="cat\nbird\n",
        data_yaml="names: [cat, dog]\nnc: 2\n",
    )
    client, app_mod = _client(monkeypatch, tmp_path)

    resp = client.post("/api/dataset/analyze-folder", json={"path": str(root)})

    assert resp.status_code == 409
    assert resp.json()["error_code"] == "DATASET_CLASSES_CONFLICT"
    assert not app_mod.LATEST_DATASET_PATH.exists()
    assert not list((tmp_path / "log").glob("dataset_report_*.json"))


def test_snapshot_uses_classes_txt_names_and_keeps_the_source_unchanged(
        monkeypatch, tmp_path):
    root = _dataset(tmp_path / "ds", classes="cat\ndog\n")
    client, app_mod = _client(monkeypatch, tmp_path)
    _capture_analyzer(monkeypatch)
    monkeypatch.setattr(app_mod, "format_dataset_summary", lambda result: {})
    assert client.post("/api/dataset/analyze-folder", json={"path": str(root)}).status_code == 200
    classes_before = _sha(root / "classes.txt")

    resp = client.post("/api/dataset/split", json={"val_ratio": 0.5, "seed": 42})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    snapshot_yaml = (Path(body["snapshot_path"]) / "data.yaml").read_text(encoding="utf-8")
    assert "cat" in snapshot_yaml and "dog" in snapshot_yaml
    assert body["class_source"]["source_kind"] == "classes.txt"
    assert _sha(root / "classes.txt") == classes_before
    assert not (root / "data.yaml").exists()


def test_snapshot_skips_a_label_with_an_unknown_class_id(monkeypatch, tmp_path):
    root = _dataset(tmp_path / "ds", classes="cat\ndog\n")
    (root / "labels" / "train" / "a.txt").write_text(
        "7 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "labels" / "train" / "b.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(
        root / "images" / "train" / "c.jpg", format="PNG")
    (root / "labels" / "train" / "c.txt").write_text(
        "1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    client, app_mod = _client(monkeypatch, tmp_path)
    _capture_analyzer(monkeypatch)
    monkeypatch.setattr(app_mod, "format_dataset_summary", lambda result: {})
    assert client.post("/api/dataset/analyze-folder", json={"path": str(root)}).status_code == 200

    resp = client.post("/api/dataset/split", json={"val_ratio": 0.5, "seed": 42})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["label_audit"]["total_images"] == 3
    assert body["label_audit"]["skipped_images"] == 1
    assert body["train_count"] + body["val_count"] == 2
