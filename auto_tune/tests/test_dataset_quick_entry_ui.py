"""5090 UI closeout B: the dataset shortcut starts at the software dataset root.

The rendered page is produced by the shipped route with a controlled dataset
index and a controlled dataset root, then the real inline scripts are executed
by ``tests/js/minidom.js``. The tests assert the offered paths, the browse start
point, and that selecting a registered dataset only fills the input.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_UI_DIR = Path(__file__).resolve().parent.parent / "ui"
_HARNESS = Path(__file__).resolve().parent / "js" / "minidom.js"

_NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(_NODE is None, reason="node is not available")


def _render_dataset_page(tmp_path, monkeypatch, *, container_root=True,
                         home_registered=False) -> Path:
    from fastapi.testclient import TestClient

    from auto_tune.ui import app as app_mod

    root = tmp_path / "datasets"
    available = root / "ds_a"
    available.mkdir(parents=True)
    (root / "detect").mkdir()
    home = tmp_path / "home"
    (home / "ds_home").mkdir(parents=True)
    latest = tmp_path / "latest_dataset.json"
    latest.write_text(json.dumps({
        "dataset_path": str(available),
        "source_dataset_path": str(available),
        "snapshot_id": "a" * 64,
        "snapshot_path": str(tmp_path / "snapshot"),
        "train_count": 8,
        "val_count": 2,
        "split": True,
        "snapshot_valid": True,
    }), encoding="utf-8")
    (tmp_path / "snapshot").mkdir()

    monkeypatch.setattr(app_mod, "LATEST_DATASET_PATH", latest)
    monkeypatch.setattr(app_mod, "_latest_snapshot_valid", lambda ld: True)
    monkeypatch.setattr(app_mod, "resolve_input_allowed_roots",
                        lambda: (root, root / "detect", home))
    if container_root:
        monkeypatch.setenv("AUTO_TUNE_DATASETS_DIR", str(root))
    else:
        monkeypatch.delenv("AUTO_TUNE_DATASETS_DIR", raising=False)

    dataset_index = [
        {"dataset_id": "d1", "display_name": "数据集 A",
         "canonical_path": str(available), "validation_status": "valid",
         "last_used_at": "2026-11-19T00:00:00Z"},
        {"dataset_id": "d2", "display_name": "失效数据集",
         "canonical_path": str(root / "missing"), "validation_status": "invalid",
         "last_used_at": None},
        {"dataset_id": "d3", "display_name": "外部数据集",
         "canonical_path": r"E:\external\ds", "validation_status": "valid",
         "last_used_at": None},
    ]
    if home_registered:
        dataset_index.insert(0, {
            "dataset_id": "d4", "display_name": "服务器主目录数据集",
            "canonical_path": str(home / "ds_home"),
            "validation_status": "valid", "last_used_at": None})
    monkeypatch.setattr(app_mod, "_load_data", lambda: {
        "dataset": None,
        "training": None,
        "project": {},
        "tuning_history": [],
        "experiment_history": [],
        "experiment_history_source": "json",
        "experiment_index_warning": None,
        "dataset_index": dataset_index,
        "dataset_analyzer_config": {},
    })

    page = tmp_path / "dataset_page.html"
    page.write_text(TestClient(app_mod.app).get("/dataset").text, encoding="utf-8")
    return page


def _run_dataset_page(page: Path, scenario: str = "dataset_quick_entry") -> dict:
    result = subprocess.run(
        [_NODE, str(_HARNESS), scenario, str(_UI_DIR), str(page)],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert result.returncode == 0, (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    assert "error" not in payload, payload.get("error")
    return payload


def test_a_folder_with_files_but_no_subfolders_is_selectable_and_says_so(
    tmp_path, monkeypatch,
):
    """The picker only lists folders; it must not call a file-bearing directory
    empty nor hide the files behind an expanded scan."""
    page = _render_dataset_page(tmp_path, monkeypatch)
    facts = _run_dataset_page(page, scenario="folder_browse_no_subfolders")

    assert facts["browsePath"] == "E:/data/123"
    assert "没有子文件夹" in facts["bodyText"]
    assert "仅显示文件夹" in facts["bodyText"]
    assert "空目录" not in facts["bodyText"]
    assert facts["selectDisabled"] is False, "the current folder stays selectable"
    assert facts["selectedPath"] == "E:/data/123"
    assert facts["fileRows"] == 0, "files are not listed or scanned"


def test_the_dataset_page_starts_at_the_software_dataset_root(tmp_path, monkeypatch):
    page = _render_dataset_page(tmp_path, monkeypatch)
    facts = _run_dataset_page(page)

    assert facts["root"] == str(tmp_path / "datasets")
    assert facts["browsePath"] == facts["root"]
    assert facts["initialInput"] == str(tmp_path / "datasets" / "ds_a")
    assert "8" in facts["currentText"] and "2" in facts["currentText"]


def test_only_selectable_registered_datasets_carry_a_path(tmp_path, monkeypatch):
    page = _render_dataset_page(tmp_path, monkeypatch)
    facts = _run_dataset_page(page)

    available = facts["available"]
    assert available is not None
    assert available["value"] == str(tmp_path / "datasets" / "ds_a")
    unavailable = [o for o in facts["options"] if o["available"] == "false"]
    assert unavailable, "the missing and out-of-root registrations stay visible"
    assert all(o["disabled"] for o in unavailable)
    assert all(o["value"] == "" for o in unavailable), (
        "an unusable registration must not offer a path to fill")


def test_selecting_a_registered_dataset_only_fills_the_input(tmp_path, monkeypatch):
    page = _render_dataset_page(tmp_path, monkeypatch)
    facts = _run_dataset_page(page)

    assert facts["afterSelect"] == str(tmp_path / "datasets" / "ds_a")
    assert facts["message"]
    assert facts["requestsAfterSelect"] == [], (
        "selection must not analyze, split, upload or otherwise touch data")


def test_a_dataset_in_the_mounted_server_home_is_selectable(tmp_path, monkeypatch):
    """The home range is a declared browse root, not only the dataset share."""
    page = _render_dataset_page(tmp_path, monkeypatch, home_registered=True)
    facts = _run_dataset_page(page)

    home_pick = [o for o in facts["options"]
                 if o["text"].startswith("服务器主目录数据集")][0]
    assert home_pick["disabled"] is False
    assert home_pick["value"] == str(tmp_path / "home" / "ds_home")


def test_the_desktop_keeps_the_existing_browse_behaviour(tmp_path, monkeypatch):
    """Without the container dataset variable there is no forced root."""
    page = _render_dataset_page(tmp_path, monkeypatch, container_root=False)
    facts = _run_dataset_page(page)

    assert facts["root"] is None
    assert facts["browsePath"] == ""
    assert facts["initialInput"] == str(tmp_path / "datasets" / "ds_a")
    unavailable = [o for o in facts["options"] if o["available"] == "false"]
    assert all(o["disabled"] for o in unavailable)


def test_the_current_dataset_is_not_offered_when_its_path_is_gone(tmp_path, monkeypatch):
    from auto_tune.ui import app as app_mod

    root = tmp_path / "datasets"
    root.mkdir()
    missing = app_mod._current_dataset_summary(
        {"source_dataset_path": str(root / "missing")}, (root,), str(root))
    outside = app_mod._current_dataset_summary(
        {"source_dataset_path": r"E:\elsewhere"}, (root,), str(root))

    assert missing["path"] is None
    assert missing["reason_code"] == "DATASET_PATH_MISSING"
    assert outside["path"] is None
    assert outside["reason_code"] == "DATASET_PATH_OUTSIDE_DATASET_ROOT"
