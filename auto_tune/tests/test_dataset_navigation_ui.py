"""Analysis / snapshot actions keep the operator on the dataset report scene.

The old success path called ``location.reload()``; after switching tabs
client-side from ``/history`` (or the root page) that reload returned to the
entered URL and hid the new report/snapshot. Success now targets the explicit
dataset report route; failures stay put and never navigate.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_tune.ui import app as app_mod

_UI_DIR = Path(__file__).resolve().parent.parent / "ui"
_HARNESS = Path(__file__).resolve().parent / "js" / "minidom.js"
_NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(_NODE is None, reason="node is not available")


def _render_page(route: str, tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(app_mod, "_load_data", lambda: {
        "dataset": None,
        "training": None,
        "project": {},
        "tuning_history": [],
        "experiment_history": [],
        "experiment_history_source": "sqlite",
        "experiment_index_warning": None,
        "dataset_index": [],
        "dataset_analyzer_config": {},
    })
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    latest = tmp_path / "log" / "latest_dataset.json"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(json.dumps({
        "dataset_path": str(source),
        "source_dataset_path": str(source),
        "split": False,
    }), encoding="utf-8")
    monkeypatch.setattr(app_mod, "LATEST_DATASET_PATH", latest)

    response = TestClient(app_mod.app).get(route)
    assert response.status_code == 200, response.text[:500]
    assert 'id="datasetAnalyzeBtn"' in response.text
    assert 'id="splitBtn"' in response.text
    page = tmp_path / (route.strip("/").replace("/", "_") or "root")
    page = page.with_suffix(".html")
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


@pytest.mark.parametrize("route", ["/", "/history", "/dataset"])
def test_dataset_analysis_success_lands_on_the_dataset_report(
        route, tmp_path, monkeypatch):
    facts = _run(_render_page(route, tmp_path, monkeypatch),
                 "dataset_analyze_navigation")

    assert facts["asked"] is True
    assert facts["href"] == "/dataset"


@pytest.mark.parametrize("route", ["/", "/history", "/dataset"])
def test_dataset_analysis_failure_stays_put(route, tmp_path, monkeypatch):
    facts = _run(_render_page(route, tmp_path, monkeypatch),
                 "dataset_analyze_failure")

    assert facts["href"] == ""
    assert "bad folder" in facts["status"]
    assert facts["buttonDisabled"] is False


@pytest.mark.parametrize("route", ["/", "/history", "/dataset"])
def test_snapshot_creation_success_lands_on_the_dataset_report(
        route, tmp_path, monkeypatch):
    facts = _run(_render_page(route, tmp_path, monkeypatch),
                 "snapshot_navigation")

    assert facts["href"] == "/dataset"
    assert "3" in facts["status"] and "1" in facts["status"]


@pytest.mark.parametrize("route", ["/", "/history", "/dataset"])
def test_snapshot_creation_failure_stays_put(route, tmp_path, monkeypatch):
    facts = _run(_render_page(route, tmp_path, monkeypatch),
                 "snapshot_navigation_failure")

    assert facts["href"] == ""
    assert facts["status"]
    assert facts["buttonDisabled"] is False


def test_training_result_analysis_keeps_its_in_place_summary(
        tmp_path, monkeypatch):
    facts = _run(_render_page("/dataset", tmp_path, monkeypatch),
                 "training_analysis_stays")

    assert facts["href"] == ""
    assert facts["resultVisible"] is True
    assert facts["status"]


def test_training_analysis_zero_metric_shows_zero_not_dash(tmp_path, monkeypatch):
    """合法 0 指标必须显示 0；只有真正缺值才显示“—”，不能把 0 当缺失。"""
    facts = _run(_render_page("/dataset", tmp_path, monkeypatch),
                 "training_analysis_zero_metric")
    # 用稳定的 ASCII 子串 "mAP50" 定位 Best/Avg 两行（标签随语言变化）
    zero_map50 = [row[1] for row in facts["zero"] if "mAP50" in row[0]]
    missing_map50 = [row[1] for row in facts["missing"] if "mAP50" in row[0]]
    assert zero_map50 == ["0", "0"]         # 合法 0 必须显示 0
    assert missing_map50 == ["—", "—"]      # 真正缺值显示 —
    # Runs with Issues 是最后一行：0 显示 0，缺值显示 —
    assert facts["zero"][-1][1] == "0"
    assert facts["missing"][-1][1] == "—"


def test_dataset_input_hints_describe_the_directory_flow(tmp_path, monkeypatch):
    html = _render_page("/dataset", tmp_path, monkeypatch).read_text(
        encoding="utf-8")

    assert "classes.txt" in html
    assert "data.yaml" in html
    assert "ZIP" not in html
