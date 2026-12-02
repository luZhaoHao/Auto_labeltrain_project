"""LLM analysis projection/restore and LLM training-ratio server validation."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_tune.ui import app as app_mod


def _stub_analysis(monkeypatch, *, llm_diag="诊断：学习率偏高", llm_error=None,
                   llm_enabled=True, suggestion=None, vision_text=None):
    monkeypatch.setattr(
        "auto_tune.modules.train_analyzer.results_parser.load_training_run",
        lambda d: {
            "name": Path(d).name,
            "results": {"total_epochs": 10, "best_epoch": 4,
                        "final_metrics": {"mAP50": 0.7, "mAP50-95": 0.4}},
            "args": {"model": "yolov8n.pt", "epochs": 10, "imgsz": 320, "batch": 2},
        },
    )
    monkeypatch.setattr("auto_tune.modules.train_analyzer.curve_analysis.analyze_loss_curves",
                        lambda r, c: {})
    monkeypatch.setattr("auto_tune.modules.train_analyzer.curve_analysis.analyze_metric_curves",
                        lambda r, c: {})
    monkeypatch.setattr("auto_tune.modules.train_analyzer.curve_analysis.detect_early_stopping",
                        lambda r, c: {})
    monkeypatch.setattr("auto_tune.modules.train_analyzer.issue_detector.detect_issues",
                        lambda r, c: [])
    monkeypatch.setattr("auto_tune.modules.train_analyzer.run_comparator.compare_runs",
                        lambda r, c: {})
    monkeypatch.setattr("auto_tune.modules.train_analyzer.run_comparator.summarize_runs",
                        lambda r, c: {"best_mAP50": 0.7, "average_mAP50": 0.7,
                                      "runs_with_issues": 0, "common_issues": [],
                                      "best_overall_run": "train1",
                                      "total_runs_analyzed": 1})
    monkeypatch.setitem(app_mod.APP_CONFIG.setdefault("llm", {}), "enabled", llm_enabled)
    monkeypatch.setitem(app_mod.APP_CONFIG.setdefault("vision", {}), "enabled",
                        vision_text is not None)
    monkeypatch.setattr(
        "auto_tune.modules.train_analyzer.llm_analyzer.analyze_with_llm",
        lambda report, cfg: {"train1": {
            "llm_diagnosis": llm_diag, "model_used": "test-model",
            "error": llm_error}})
    monkeypatch.setattr(
        app_mod, "generate_suggestion",
        lambda *a, **k: suggestion or {
            "diagnosis": "诊断", "action": "降低学习率",
            "hyperparameter_changes": {"lr0": 0.0005},
            "training_overrides": {}, "error": None})
    if vision_text is not None:
        monkeypatch.setattr(
            "auto_tune.modules.train_analyzer.vision_analyzer.multimodal_consult",
            lambda *a, **k: {"analysis": vision_text, "error": None})


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "detect" / "train1"
    run.mkdir(parents=True)
    (run / "args.yaml").write_text(
        "model: yolov8n.pt\nepochs: 10\nimgsz: 320\nbatch: 2\n", encoding="utf-8")
    (run / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.5\n", encoding="utf-8")
    return run


def _client_env(monkeypatch, tmp_path):
    log = tmp_path / "log"
    log.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_mod, "resolve_input_allowed_roots", lambda: (tmp_path.resolve(),))
    monkeypatch.setitem(app_mod.APP_CONFIG, "input_safety", {"allowed_roots": []})
    app_mod._invalidate_cache("load_data")
    return log


def test_analyze_folder_returns_run_bound_ai_diagnosis_and_suggestion(tmp_path, monkeypatch):
    _stub_analysis(monkeypatch, vision_text="视觉：类别不均衡")
    log = _client_env(monkeypatch, tmp_path)
    run = _run_dir(tmp_path)

    resp = TestClient(app_mod.app).post(
        "/api/training/analyze-folder", json={"path": str(run)})

    assert resp.status_code == 200, resp.text
    analysis = resp.json()["analysis"]
    assert analysis["run_name"] == "train1"
    assert analysis["metrics_status"] == "ok"
    assert analysis["llm"]["status"] == "ok"
    assert "学习率偏高" in analysis["llm"]["diagnosis"]
    assert analysis["suggestion"]["status"] == "ok"
    assert analysis["suggestion"]["hyperparameter_changes"] == {"lr0": 0.0005}
    assert analysis["vision"]["status"] == "ok"
    assert analysis["training_conditions"]["model"] == "yolov8n.pt"

    pointer = json.loads((log / "latest_training_analysis.json").read_text(encoding="utf-8"))
    assert pointer["report_path"] == analysis["report_path"]
    assert Path(pointer["report_path"]).is_file()


def test_analysis_restore_is_read_only_and_shows_reference_label(tmp_path, monkeypatch):
    _stub_analysis(monkeypatch)
    log = _client_env(monkeypatch, tmp_path)
    run = _run_dir(tmp_path)
    TestClient(app_mod.app).post("/api/training/analyze-folder", json={"path": str(run)})

    snapshot = app_mod._read_training_analysis_snapshot()
    assert snapshot is not None
    assert snapshot["run_name"] == "train1"
    assert snapshot["is_reference"] is True

    from auto_tune.ui.app import _jinja_env
    html = _jinja_env.get_template("single_page.html").render(
        _=lambda s: s, current_lang="zh", active_page="training",
        dataset=None, training=None, project={}, tuning_history=[],
        experiment_history=[], dataset_index=[], training_config={},
        dataset_analyzer_config={}, ai_config={}, latest_training_analysis=snapshot)
    assert "train1" in html
    assert "学习率偏高" in html
    assert "Reference analysis (last manual analysis)" in html
    assert "This is a saved reference analysis" in html


def test_llm_disabled_is_not_reported_as_success(tmp_path, monkeypatch):
    _stub_analysis(monkeypatch, llm_enabled=False, llm_diag="")
    _client_env(monkeypatch, tmp_path)
    run = _run_dir(tmp_path)
    resp = TestClient(app_mod.app).post(
        "/api/training/analyze-folder", json={"path": str(run)})
    analysis = resp.json()["analysis"]
    assert analysis["llm"]["status"] == "disabled"
    assert analysis["suggestion"]["status"] == "not_run"
    assert analysis["metrics_status"] == "ok"


def test_llm_failure_is_reported_as_failure(tmp_path, monkeypatch):
    _stub_analysis(monkeypatch, llm_diag="", llm_error="network_failed")
    _client_env(monkeypatch, tmp_path)
    run = _run_dir(tmp_path)
    resp = TestClient(app_mod.app).post(
        "/api/training/analyze-folder", json={"path": str(run)})
    analysis = resp.json()["analysis"]
    assert analysis["llm"]["status"] == "error"
    assert analysis["llm"]["error"] == "network_failed"


@pytest.mark.parametrize("value", [9, 101, 50.0, "50", True, None])
def test_llm_train_ratio_is_validated_on_the_server(value):
    resp = TestClient(app_mod.app).post(
        "/tuning/start", json={"mode": "dry_run", "train_ratio_percent": value})
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "INVALID_TRAIN_RATIO"


@pytest.mark.parametrize(("field", "value"), [
    ("imgsz", "640"), ("imgsz", 100), ("imgsz", True), ("imgsz", 16),
    ("batch", 0), ("batch", 300), ("batch", 8.0), ("batch", True),
    ("model_id", "yolov8n.pt"), ("model_id", "sha256:XYZ"),
])
def test_llm_training_conditions_are_validated_on_the_server(field, value):
    resp = TestClient(app_mod.app).post(
        "/tuning/start", json={"mode": "dry_run", "train_ratio_percent": 100,
                               field: value})
    assert resp.status_code == 422
    assert resp.json().get("error_code") in ("INVALID_TRAINING_CONDITION",
                                             "MODEL_ID_INVALID")


def test_llm_raw_model_path_is_still_forbidden():
    resp = TestClient(app_mod.app).post(
        "/tuning/start", json={"mode": "dry_run", "model": "yolov8n.pt"})
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "LLM_MODEL_OVERRIDE_FORBIDDEN"


def test_reference_conditions_refuses_path_traversal():
    resp = TestClient(app_mod.app).get(
        "/api/training/reference-conditions", params={"run_name": "../secret"})
    assert resp.status_code == 400
    assert resp.json()["error_code"] == "REFERENCE_RUN_INVALID"
