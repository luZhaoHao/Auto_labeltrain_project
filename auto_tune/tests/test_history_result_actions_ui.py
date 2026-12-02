"""History result actions executed as real page logic (minidom, no I/O)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

_UI_DIR = Path(__file__).resolve().parent.parent / "ui"
_HARNESS = Path(__file__).resolve().parent / "js" / "minidom.js"
_NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(_NODE is None, reason="node is not available")


def _render_history_page(tmp_path, monkeypatch) -> Path:
    from fastapi.testclient import TestClient

    from auto_tune.ui import app as app_mod

    exp = {
        "run_id": "manual:00000000-0000-4000-8000-0000000000aa",
        "run_name": "train5",
        "source": "manual",
        "status": "completed",
        "analysis_status": "completed",
        "dataset_id": None,
        "params": {"model": "yolov8m.pt", "epochs": 100},
        "metrics": {"mAP50": 0.8},
        "artifacts": {"report_path": None},
    }
    monkeypatch.setattr(app_mod, "_load_data", lambda: {
        "dataset": None,
        "training": None,
        "project": {},
        "tuning_history": [],
        "experiment_history": [exp],
        "experiment_history_source": "sqlite",
        "experiment_index_warning": None,
        "dataset_index": [],
        "dataset_analyzer_config": {},
    })
    response = TestClient(app_mod.app).get("/history")
    assert response.status_code == 200, response.text[:500]
    assert 'id="historyBody"' in response.text
    page = tmp_path / "history_page.html"
    page.write_text(response.text, encoding="utf-8")
    return page


def _run(page: Path, scenario: str) -> dict:
    result = subprocess.run(
        [_NODE, str(_HARNESS), scenario, str(_UI_DIR), str(page)],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert result.returncode == 0, (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    assert "error" not in payload, payload.get("error")
    return payload


def test_history_menu_offers_download_browse_and_copy_by_identity(
        tmp_path, monkeypatch):
    facts = _run(_render_history_page(tmp_path, monkeypatch),
                 "history_result_actions")

    assert facts["runIdInRow"] == "manual:00000000-0000-4000-8000-0000000000aa"
    labels = facts["labels"]
    assert any("PT" in label for label in labels)
    assert any("结果目录" in label or "Results" in label for label in labels)
    assert any("服务器路径" in label or "server path" in label for label in labels)
    assert facts["closedByOutsideClick"] is True
    assert facts["closedByEscape"] is True
    assert facts["ptStatusAsked"] is True
    assert facts["ptButtonVisible"] is True
    assert facts["downloadAfterEnter"] and any(
        "best-pt?run_name=train5" in url for url in facts["downloadAfterEnter"])
    assert facts["alertsAfterMissingPt"], "a missing PT must explain itself"
    assert facts["locationAsked"] is True
    assert any("/srv/auto-tune/detect/train5" in text
               for text in facts["clipboard"])


def test_snapshot_location_is_copyable_and_browsable_without_a_shell(
        tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from auto_tune.ui import app as app_mod

    snapshot_id = "a" * 64
    snap_root = tmp_path / "log" / "dataset_snapshots"
    snap = snap_root / snapshot_id
    snap.mkdir(parents=True)
    (snap / "data.yaml").write_text("names: {0: cat}\n", encoding="utf-8")
    (snap / "manifest.json").write_text(json.dumps({
        "snapshot_id": snapshot_id, "train_count": 4, "val_count": 1,
        "background_count": 0,
    }), encoding="utf-8")
    latest = tmp_path / "log" / "latest_dataset.json"
    latest.write_text(json.dumps({
        "dataset_path": str(tmp_path / "source"),
        "source_dataset_path": str(tmp_path / "source"),
        "snapshot_id": snapshot_id,
        "snapshot_path": str(snap),
        "data_yaml_path": str(snap / "data.yaml"),
        "train_count": 4,
        "val_count": 1,
        "split": True,
    }), encoding="utf-8")
    (tmp_path / "source").mkdir()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_mod, "LATEST_DATASET_PATH", latest)
    monkeypatch.setattr(app_mod, "DATASET_SNAPSHOT_ROOT", snap_root)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {
        str(snap_root.resolve()): "/srv/auto-tune/log/dataset_snapshots",
    })
    response = TestClient(app_mod.app).get("/dataset")
    assert response.status_code == 200, response.text[:500]
    assert 'id="snapshotLocation"' in response.text
    page = tmp_path / "dataset_page.html"
    page.write_text(response.text, encoding="utf-8")

    facts = _run(page, "snapshot_location_entry")

    assert facts["copyButtons"] >= 2
    assert any("/srv/auto-tune/log/dataset_snapshots" in text
               for text in facts["clipboard"])
    assert facts["filesAsked"] is True
    assert facts["modalVisible"] is True
    assert "data.yaml" in facts["browserText"] and "images" in facts["browserText"]
    assert "/srv/auto-tune/log/dataset_snapshots" in facts["locationText"]
    # the server's real absolute path is the primary label; the container path
    # is auxiliary only
    assert "服务器位置" in facts["browserServerText"]
    assert "/srv/auto-tune/log/dataset_snapshots" in facts["browserServerText"]
    assert "容器位置" in facts["browserPathText"]
    assert "/opt/auto-tune/log/dataset_snapshots" in facts["browserPathText"]


def test_the_detail_modal_opens_the_same_verified_run(tmp_path, monkeypatch):
    facts = _run(_render_history_page(tmp_path, monkeypatch),
                 "history_detail_result_actions")

    assert facts["modalVisible"] is True
    assert facts["browsePresent"] is True
    url = unquote(facts["browseUrl"] or "")
    assert "manual:00000000-0000-4000-8000-0000000000ee" in url


def test_without_path_mappings_copy_is_disabled_but_browsing_works(
        tmp_path, monkeypatch):
    facts = _run(_render_history_page(tmp_path, monkeypatch),
                 "history_actions_without_server_mapping")

    # never copy a container/relative/null path in place of the server path
    assert facts["clipboardAfterCopy"] == []
    assert any("服务器路径未配置" in text or "not configured" in text
               for text in facts["alertsAfterCopy"])

    # the controlled read-only browser still works
    assert facts["visibleBrowsePresent"] is True
    assert facts["browseUrl"] and facts["secondBrowseUrl"]
    first_url = unquote(facts["browseUrl"])
    second_url = unquote(facts["secondBrowseUrl"])
    third_url = unquote(facts["thirdBrowseUrl"] or "")
    assert "manual:00000000-0000-4000-8000-0000000000cc" in first_url
    assert "run_name=train7" in first_url
    assert first_url == second_url

    # another task never reuses the previous browser target
    assert "manual:00000000-0000-4000-8000-0000000000dd" in third_url
    assert "0000000000cc" not in third_url

    assert "服务器路径未配置" in facts["browserServerText"] or \
        "not configured" in facts["browserServerText"]
    assert "容器位置" in facts["browserPathText"] or \
        "Container location" in facts["browserPathText"]
    assert facts["browserCopyDisabled"] is True
