"""Published snapshot location projection and bounded read-only browsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_tune.ui import app as app_mod

SNAPSHOT_ID = "a" * 64


def _snapshot(root: Path, snapshot_id: str = SNAPSHOT_ID) -> Path:
    snap = root / snapshot_id
    (snap / "images" / "train").mkdir(parents=True)
    (snap / "images" / "train" / "img0.jpg").write_bytes(b"img")
    (snap / "data.yaml").write_text("names: {0: cat}\n", encoding="utf-8")
    (snap / "manifest.json").write_text(json.dumps({
        "snapshot_id": snapshot_id,
        "train_count": 3,
        "val_count": 1,
        "background_count": 0,
    }), encoding="utf-8")
    return snap


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    root = tmp_path / "dataset_snapshots"
    root.mkdir()
    monkeypatch.setattr(app_mod, "DATASET_SNAPSHOT_ROOT", root)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {
        str(root.resolve()): "/srv/auto-tune/log/dataset_snapshots",
    })
    return root


def test_location_returns_counts_and_both_spellings(snapshots):
    _snapshot(snapshots)
    client = TestClient(app_mod.app)

    resp = client.get("/api/datasets/snapshots/" + SNAPSHOT_ID + "/location")

    assert resp.status_code == 200
    body = resp.json()
    assert body["snapshot_id"] == SNAPSHOT_ID
    assert body["train_count"] == 3
    assert body["val_count"] == 1
    assert body["container_path"].endswith(SNAPSHOT_ID)
    assert body["server_path"] == \
        "/srv/auto-tune/log/dataset_snapshots/" + SNAPSHOT_ID
    assert body["data_yaml_container_path"].endswith("data.yaml")


def test_without_mappings_the_location_is_null_but_browsing_still_works(
        snapshots, monkeypatch):
    _snapshot(snapshots)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {})
    client = TestClient(app_mod.app)

    location = client.get("/api/datasets/snapshots/" + SNAPSHOT_ID + "/location")
    assert location.status_code == 200
    assert location.json()["server_path"] is None
    assert location.json()["container_path"]

    files = client.get("/api/datasets/snapshots/" + SNAPSHOT_ID + "/files")
    assert files.status_code == 200
    assert files.json()["location"]["server_path"] is None
    assert {entry["name"] for entry in files.json()["entries"]} >= {
        "images", "data.yaml"}


def test_files_are_listed_read_only_and_bounded(snapshots):
    _snapshot(snapshots)
    client = TestClient(app_mod.app)
    base = "/api/datasets/snapshots/" + SNAPSHOT_ID + "/files"

    root = client.get(base)
    assert root.status_code == 200
    names = {entry["name"] for entry in root.json()["entries"]}
    assert {"images", "data.yaml", "manifest.json"} <= names

    nested = client.get(base + "?path=images/train")
    assert nested.status_code == 200
    assert [entry["name"] for entry in nested.json()["entries"]] == ["img0.jpg"]
    assert nested.json()["location"]["server_path"].endswith(SNAPSHOT_ID)

    escaped = client.get(base + "?path=../")
    assert escaped.status_code == 400
    assert escaped.json()["error_code"] == "SNAPSHOT_PATH_NOT_ALLOWED"


def test_the_snapshot_card_disables_copy_when_no_mapping_is_configured(
        tmp_path, monkeypatch):
    snap_root = tmp_path / "log" / "dataset_snapshots"
    snap = _snapshot(snap_root)
    latest = tmp_path / "log" / "latest_dataset.json"
    latest.write_text(json.dumps({
        "dataset_path": str(snap),
        "source_dataset_path": str(snap),
        "snapshot_id": SNAPSHOT_ID,
        "snapshot_path": str(snap),
        "data_yaml_path": str(snap / "data.yaml"),
        "train_count": 3,
        "val_count": 1,
        "background_count": 0,
        "split": True,
    }), encoding="utf-8")
    monkeypatch.setattr(app_mod, "LATEST_DATASET_PATH", latest)
    monkeypatch.setattr(app_mod, "DATASET_SNAPSHOT_ROOT", snap_root)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {})
    monkeypatch.setattr(app_mod, "_load_data", lambda: {
        "dataset": None, "training": None, "project": {},
        "tuning_history": [], "experiment_history": [],
        "experiment_history_source": "sqlite",
        "experiment_index_warning": None, "dataset_index": [],
        "dataset_analyzer_config": {},
    })
    html = TestClient(app_mod.app).get("/dataset").text

    assert "snapshotCopyServer" in html
    assert "服务器路径未配置" in html
    assert "data-snapshot-id" in html  # browsing stays available
    # the configured-path branch must not render a copyable path
    assert 'data-copy-text=""' not in html


def _try_symlink(target: Path, link: Path) -> None:
    import os

    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not permitted: {exc}")


def test_a_linked_snapshot_directory_is_refused(snapshots):
    outside = snapshots.parent / "outside"
    _snapshot(outside)
    _try_symlink(outside / SNAPSHOT_ID, snapshots / SNAPSHOT_ID)
    client = TestClient(app_mod.app)

    resp = client.get("/api/datasets/snapshots/" + SNAPSHOT_ID + "/location")

    assert resp.status_code == 409
    assert resp.json()["error_code"] == "SNAPSHOT_INVALID"


def test_a_snapshot_root_replaced_by_a_link_is_refused(tmp_path, monkeypatch):
    real = tmp_path / "real_snapshots"
    real.mkdir()
    _snapshot(real)
    linked = tmp_path / "linked_snapshots"
    _try_symlink(real, linked)
    monkeypatch.setattr(app_mod, "DATASET_SNAPSHOT_ROOT", linked)
    client = TestClient(app_mod.app)

    location = client.get(
        "/api/datasets/snapshots/" + SNAPSHOT_ID + "/location")
    files = client.get(
        "/api/datasets/snapshots/" + SNAPSHOT_ID + "/files")

    assert location.status_code == 409
    assert location.json()["error_code"] == "SNAPSHOT_INVALID"
    assert files.status_code == 409
    assert files.json()["error_code"] == "SNAPSHOT_INVALID"


def test_an_unknown_or_mismatched_snapshot_is_refused(snapshots):
    client = TestClient(app_mod.app)
    unknown = client.get(
        "/api/datasets/snapshots/" + "b" * 64 + "/location")
    assert unknown.status_code == 404
    assert unknown.json()["error_code"] == "SNAPSHOT_NOT_FOUND"

    snap = _snapshot(snapshots)
    (snap / "manifest.json").write_text(json.dumps({
        "snapshot_id": "c" * 64,
    }), encoding="utf-8")
    mismatch = client.get(
        "/api/datasets/snapshots/" + SNAPSHOT_ID + "/location")
    assert mismatch.status_code == 409
    assert mismatch.json()["error_code"] == "SNAPSHOT_INVALID"
