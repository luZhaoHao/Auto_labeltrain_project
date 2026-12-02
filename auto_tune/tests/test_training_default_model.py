"""Ordinary training default initial weight: server authority + real page logic.

The modal used to open with 100/640/16 but an empty weight selector even though
the controlled library held ``yolov8m.pt``. The fix binds the configured
``model_id`` after the asynchronous library list arrives, preserving an explicit
user choice and never substituting another weight.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_tune.modules.model_store.service import ModelStore
from auto_tune.ui import app as app_mod

_UI_DIR = Path(__file__).resolve().parent.parent / "ui"
_HARNESS = Path(__file__).resolve().parent / "js" / "minidom.js"
_NODE = shutil.which("node")

_BASE_APP_CONFIG = copy.deepcopy(app_mod.APP_CONFIG)


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch):
    monkeypatch.setattr(app_mod, "APP_CONFIG", copy.deepcopy(_BASE_APP_CONFIG))
    app_mod._invalidate_cache("load_data")
    yield
    app_mod._invalidate_cache("load_data")


def _store(tmp_path, names):
    root = tmp_path / "weights"
    root.mkdir()
    for name in names:
        (root / name).write_bytes(b"weights:" + name.encode())
    return ModelStore(root)


def _configure(monkeypatch, store, project_model=None, training_model=None):
    monkeypatch.setattr(app_mod, "_MODEL_STORE", store)
    project = {} if project_model is None else {"model": project_model}
    training = {} if training_model is None else {"model": training_model}
    monkeypatch.setattr(app_mod, "APP_CONFIG", {
        **copy.deepcopy(_BASE_APP_CONFIG), "project": project, "training": training})


def test_project_model_wins_over_training_model(tmp_path, monkeypatch):
    _configure(monkeypatch, _store(tmp_path, ["yolov8m.pt", "yolov8n.pt"]),
               project_model="yolov8m.pt", training_model="yolov8n.pt")

    body = TestClient(app_mod.app).get("/api/training/defaults").json()

    assert body["model"]["available"] is True
    assert body["model"]["name"] == "yolov8m.pt"
    assert body["model"]["source"] == "project.model"
    assert str(body["model"]["model_id"]).startswith("sha256:")


def test_training_model_is_used_when_project_has_none(tmp_path, monkeypatch):
    _configure(monkeypatch, _store(tmp_path, ["yolov8m.pt", "yolov8n.pt"]),
               training_model="yolov8n.pt")

    body = TestClient(app_mod.app).get("/api/training/defaults").json()

    assert body["model"]["name"] == "yolov8n.pt"
    assert body["model"]["source"] == "training.model"


def test_unconfigured_falls_back_to_the_single_yolov8m_default(
        tmp_path, monkeypatch):
    _configure(monkeypatch, _store(tmp_path, ["yolov8m.pt", "yolov8n.pt"]))

    body = TestClient(app_mod.app).get("/api/training/defaults").json()

    assert body["model"]["name"] == "yolov8m.pt"
    assert body["model"]["source"] == "fallback:yolov8m.pt"


def test_configured_but_missing_weight_is_reported_not_replaced(
        tmp_path, monkeypatch):
    _configure(monkeypatch, _store(tmp_path, ["yolov8n.pt"]),
               project_model="yolov8m.pt")

    body = TestClient(app_mod.app).get("/api/training/defaults").json()

    assert body["model"]["available"] is False
    assert body["model"]["model_id"] is None
    assert body["model"]["reason_code"] == "MODEL_CONFIG_INVALID"


def test_no_configured_and_no_default_file_is_explicitly_missing(
        tmp_path, monkeypatch):
    _configure(monkeypatch, _store(tmp_path, ["yolov8n.pt"]))

    body = TestClient(app_mod.app).get("/api/training/defaults").json()

    assert body["model"]["available"] is False
    assert body["model"]["reason_code"] == "MODEL_MISSING"


def test_the_projection_never_carries_a_server_path(tmp_path, monkeypatch):
    _configure(monkeypatch, _store(tmp_path, ["yolov8m.pt"]))
    response = TestClient(app_mod.app).get("/api/training/defaults")

    assert response.status_code == 200
    assert str(tmp_path) not in response.text
    assert "path" not in json.dumps(response.json()["model"]).lower()


# ── the real page logic ──────────────────────────────────────────────────


def _render_page(tmp_path) -> Path:
    response = TestClient(app_mod.app).get("/agent_suggestion")
    assert response.status_code == 200, response.text[:500]
    assert 'id="trainModelSelect"' in response.text
    page = tmp_path / "training_modal_page.html"
    page.write_text(response.text, encoding="utf-8")
    return page


@pytest.mark.skipif(_NODE is None, reason="node is not available")
def test_page_binds_configured_model_after_the_async_list(tmp_path):
    result = subprocess.run(
        [_NODE, str(_HARNESS), "training_default_model", str(_UI_DIR),
         str(_render_page(tmp_path))],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert result.returncode == 0, (result.stdout or "") + (result.stderr or "")
    facts = json.loads(result.stdout)
    assert "error" not in facts, facts.get("error")

    assert facts["boundValue"].startswith("sha256:")
    assert "yolov8m.pt" in facts["boundHint"]
    # the delivery defaults themselves are untouched
    assert facts["epochs"] == "100"
    assert facts["imgsz"] == "640"
    assert facts["batch"] == "16"
    # an explicit user choice survives a list refresh and a reopen
    assert facts["afterRefresh"].startswith("sha256:")
    assert facts["afterRefresh"] != facts["boundValue"]
    assert facts["afterReopen"] == facts["afterRefresh"]
    # a late default response cannot override a newer choice
    assert facts["afterLate"] == facts["afterRefresh"]
    # a missing configured weight stays visibly unavailable
    assert facts["missingValue"] == ""
    assert facts["missingHint"]
    # the submitted id is the displayed id
    assert facts["submitModelId"] == facts["submitDisplayed"]
