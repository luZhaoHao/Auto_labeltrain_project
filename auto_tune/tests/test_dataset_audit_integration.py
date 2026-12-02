"""Dataset audit wiring: analyze-folder, snapshot, page rendering, home start."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from auto_tune.ui import app as app_mod
from auto_tune.ui.components.dataset_panel import get_dataset_report


def _image(path: Path, size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(30, 90, 150)).save(path, format="PNG")


def _label(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")


def _write_yaml(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "names:\n  0: OK\n  1: CQ\nnc: 2\n", encoding="utf-8")


def _build_dataset(root: Path):
    _write_yaml(root)
    _image(root / "images/train/a.png")
    _label(root / "labels/train/a.txt", ["0 0.5 0.5 0.2 0.2"])
    _image(root / "images/train/b.png")
    _label(root / "labels/train/b.txt", ["1 0.5 0.5 0.2 0.2"])
    _image(root / "images/val/c.png")
    _label(root / "labels/val/c.txt", ["0 0.4 0.4 0.1 0.1"])
    _image(root / "images/train/bad.png")
    _label(root / "labels/train/bad.txt", ["0 0.5 1.019792 0.2 0.2"])


def _use_tmp_log(monkeypatch, tmp_path):
    log_dir = tmp_path / "log"
    log_dir.mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_mod, "LATEST_DATASET_PATH", log_dir / "latest_dataset.json")
    monkeypatch.setattr(app_mod, "DATASET_SNAPSHOT_ROOT", log_dir / "dataset_snapshots")
    monkeypatch.setattr(app_mod, "resolve_input_allowed_roots", lambda: (tmp_path.resolve(),))
    monkeypatch.setitem(app_mod.APP_CONFIG, "input_safety", {"allowed_roots": []})
    app_mod._invalidate_cache("load_data")
    return log_dir


def _client():
    return TestClient(app_mod.app)


def test_empty_dataset_folder_returns_structured_error_without_registration(
        tmp_path, monkeypatch):
    _use_tmp_log(monkeypatch, tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    _write_yaml(empty)

    resp = _client().post("/api/dataset/analyze-folder", json={"path": str(empty)})

    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["status"] == "error"
    assert body["error_code"] == "DATASET_NO_IMAGES"
    assert body["label_audit"]["total_images"] == 0
    assert not (tmp_path / "log" / "latest_dataset.json").exists()
    assert list((tmp_path / "log").glob("dataset_report_*.json")) == []


def test_labels_only_folder_returns_structured_error(tmp_path, monkeypatch):
    _use_tmp_log(monkeypatch, tmp_path)
    only_labels = tmp_path / "labels_only"
    (only_labels / "labels").mkdir(parents=True)
    _write_yaml(only_labels)

    resp = _client().post("/api/dataset/analyze-folder", json={"path": str(only_labels)})
    assert resp.status_code == 422
    assert resp.json()["label_audit"]["total_images"] == 0


def test_all_invalid_images_are_reported_and_block_snapshot(tmp_path, monkeypatch):
    _use_tmp_log(monkeypatch, tmp_path)
    bad = tmp_path / "all_bad"
    _write_yaml(bad)
    _image(bad / "a.png")
    _label(bad / "a.txt", ["0 0.5 1.019792 0.2 0.2"])
    _image(bad / "b.png")
    _label(bad / "b.txt", ["0 0.5 1.5 0.2 0.2"])

    resp = _client().post("/api/dataset/analyze-folder", json={"path": str(bad)})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "DATASET_NO_USABLE_IMAGES"
    assert body["label_audit"]["usable_images"] == 0
    assert not (tmp_path / "log" / "latest_dataset.json").exists()

    split = _client().post("/api/dataset/split", json={"val_ratio": 0.5, "seed": 42})
    assert split.status_code == 400
    assert split.json()["error_code"] == "SNAPSHOT_VALIDATION_FAILED"


def test_analysis_registers_audit_counts_and_snapshot_is_consistent(tmp_path, monkeypatch):
    log_dir = _use_tmp_log(monkeypatch, tmp_path)
    ds = tmp_path / "ds"
    _build_dataset(ds)

    resp = _client().post("/api/dataset/analyze-folder", json={"path": str(ds)})
    assert resp.status_code == 200, resp.text
    summary = resp.json()["summary"]
    assert summary["total_images"] == 3
    assert summary["label_audit"]["total_images"] == 4
    assert summary["label_audit"]["skipped_images"] == 1

    latest = json.loads((log_dir / "latest_dataset.json").read_text(encoding="utf-8"))
    assert latest["label_audit"]["skipped_images"] == 1

    split = _client().post("/api/dataset/split", json={"val_ratio": 0.34, "seed": 42})
    assert split.status_code == 200, split.text
    body = split.json()
    assert body["train_count"] + body["val_count"] == 3
    assert body["label_audit"]["total_images"] == 4
    assert body["label_audit"]["skipped_images"] == 1

    manifest = json.loads(
        (Path(body["manifest_path"])).read_text(encoding="utf-8")
    )
    assert manifest["label_audit"]["skipped_images"] == 1
    assert {s["source_image"] for s in manifest["samples"]} == {
        "images/train/a.png", "images/train/b.png", "images/val/c.png",
    }


def test_dataset_page_shows_only_the_short_audit_line(tmp_path, monkeypatch):
    from auto_tune.modules.dataset_analyzer.analyzer import analyze_dataset
    from auto_tune.ui.components.dataset_panel import format_dataset_summary

    ds = tmp_path / "ds"
    _build_dataset(ds)
    report = analyze_dataset(str(ds), {"names": {0: "OK", 1: "CQ"}}, {})
    summary = format_dataset_summary(report)
    monkeypatch.setattr(app_mod, "_load_data", lambda: {
        "dataset": summary,
        "training": None,
        "project": {},
        "tuning_history": [],
        "experiment_history": [],
        "experiment_history_source": "sqlite",
        "experiment_index_warning": None,
        "dataset_index": [],
        "dataset_analyzer_config": {},
    })
    response = _client().get("/dataset")
    assert response.status_code == 200, response.text[:500]
    text = response.text
    assert 'id="datasetAuditSkip"' in text
    assert "异常图片 1 张，训练时将跳过" in text
    assert "bad.png" not in text


def test_failed_report_renders_whole_spa_and_never_requires_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "_load_data", lambda: {
        "dataset": {"error": "No images found", "label_audit": {"skipped_images": 0}},
        "training": None,
        "project": {},
        "tuning_history": [],
        "experiment_history": [],
        "experiment_history_source": "sqlite",
        "experiment_index_warning": None,
        "dataset_index": [],
        "dataset_analyzer_config": {},
    })
    for route in ("/", "/dataset", "/training", "/history"):
        response = _client().get(route)
        assert response.status_code == 200, (route, response.text[:300])
        assert 'id="datasetAnalysisError"' in response.text


def test_corrupted_report_file_does_not_break_the_page(tmp_path):
    log = tmp_path / "log"
    log.mkdir()
    (log / "dataset_report_ds_1.json").write_text("{not json", encoding="utf-8")
    report = get_dataset_report(str(log))
    assert report["error_code"] == "DATASET_REPORT_UNREADABLE"
    assert "error" in report


def test_home_is_only_a_start_when_it_is_a_declared_root(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(app_mod, "CONTAINER_HOME_ROOT", str(home))
    monkeypatch.setattr(app_mod, "_path_within", lambda child, parent: str(child).startswith(str(parent)))

    assert app_mod._container_home_root((home.resolve(),)) == str(home.resolve())
    assert app_mod._container_home_root(()) is None
    assert app_mod._container_home_root(((tmp_path / "datasets").resolve(),)) is None


def test_dataset_picker_starts_at_home_but_open_root_keeps_dataset_share():
    from auto_tune.ui.app import _jinja_env
    template = _jinja_env.get_template("single_page.html")
    html = template.render(
        _=lambda s: s, current_lang="zh", active_page="dataset",
        dataset=None, project={}, training=None, tuning_history=[],
        experiment_history=[], dataset_index=[], training_config={},
        dataset_analyzer_config={}, ai_config={},
        dataset_browse_start="/data/home",
        dataset_quick_root="/data/datasets",
    )
    assert 'window._DATASET_BROWSE_START = "/data/home";' in html
    assert 'window._DATASET_BROWSE_ROOT = "/data/datasets";' in html
    assert "path = window._DATASET_BROWSE_START;" in html
    assert "var root = window._DATASET_BROWSE_ROOT;" in html
