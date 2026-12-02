"""Verified best.pt download / result-directory resolution by run identity."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_tune.modules.local_index import LocalIndexConfig, LocalIndexService
from auto_tune.ui import app as app_mod


def _make_run(root: Path, name: str, *, best: bytes = b"best-weights"):
    run_dir = root / "detect" / name
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "args.yaml").write_text("epochs: 1\n", encoding="utf-8")
    (run_dir / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.5\n", encoding="utf-8")
    if best is not None:
        (run_dir / "weights" / "best.pt").write_bytes(best)
    (run_dir / "weights" / "initial.pt").write_bytes(b"coco-initial")
    return run_dir


@pytest.fixture
def service(tmp_path, monkeypatch):
    svc = LocalIndexService(LocalIndexConfig(
        database_path=tmp_path / "index.db",
        backup_dir=tmp_path / "backups",
    ))
    svc.initialize()
    monkeypatch.setattr(app_mod, "_local_index_service", lambda: svc)
    monkeypatch.setitem(app_mod.APP_CONFIG, "input_safety", {"allowed_roots": []})
    return svc


def _index(svc, run_dir, *, run_id="manual:00000000-0000-4000-8000-000000000001",
           run_name="train1", status="completed", runtime_run_id=None):
    svc.index_experiment({
        "run_id": run_id,
        "run_name": run_name,
        "source": "manual" if run_id.startswith("manual") else "tuning",
        "status": status,
        "params": {"model": "yolov8m.pt"},
        "metrics": {"mAP50": 0.5},
        "artifacts": {"run_dir": str(run_dir)},
    }, runtime_run_id=runtime_run_id)


def test_best_pt_download_uses_the_verified_run_file(service, tmp_path):
    run_dir = _make_run(tmp_path, "train1", best=b"real-best")
    _index(service, run_dir)
    client = TestClient(app_mod.app)

    status = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt-status")
    assert status.status_code == 200
    assert status.json()["available"] is True

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt")

    assert resp.status_code == 200
    assert resp.content == b"real-best"
    assert "best.pt" in resp.headers["content-disposition"]
    assert b"coco-initial" not in resp.content


def test_a_missing_best_pt_is_a_clear_404(service, tmp_path):
    run_dir = _make_run(tmp_path, "train1", best=None)
    _index(service, run_dir)
    client = TestClient(app_mod.app)

    status = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt-status")
    assert status.json()["available"] is False
    assert status.json()["reason_code"] == "BEST_PT_MISSING"

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt")
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "BEST_PT_MISSING"


def test_an_unfinished_run_never_serves_a_weight(service, tmp_path):
    run_dir = _make_run(tmp_path, "train1")
    _index(service, run_dir, status="failed")
    client = TestClient(app_mod.app)

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt")

    assert resp.status_code == 409
    assert resp.json()["error_code"] == "RUN_NOT_COMPLETED"


def test_an_unindexed_identity_is_not_guessed(service):
    client = TestClient(app_mod.app)

    resp = client.get("/api/experiments/manual:not-indexed/best-pt")

    assert resp.status_code == 404
    assert resp.json()["error_code"] == "EXPERIMENT_NOT_FOUND"


def test_a_tuning_session_selects_the_named_iteration_not_the_first(
        service, tmp_path):
    first = _make_run(tmp_path, "at1", best=b"first-best")
    second = _make_run(tmp_path, "at2", best=b"second-best")
    session = "tuning:00000000-0000-4000-8000-000000000002"
    _index(service, first, run_id=session, run_name="at1",
           runtime_run_id=session)
    _index(service, second, run_id=session, run_name="at2",
           runtime_run_id=session)
    client = TestClient(app_mod.app)

    resp = client.get(
        "/api/experiments/" + session + "/best-pt?run_name=at1")

    assert resp.status_code == 200
    assert resp.content == b"first-best"


def test_a_named_iteration_that_is_not_there_never_falls_back(service, tmp_path):
    first = _make_run(tmp_path, "at1", best=b"first-best")
    second = _make_run(tmp_path, "at2", best=b"second-best")
    session = "tuning:00000000-0000-4000-8000-000000000002"
    _index(service, first, run_id=session, run_name="at1",
           runtime_run_id=session)
    _index(service, second, run_id=session, run_name="at2",
           runtime_run_id=session)
    client = TestClient(app_mod.app)

    resp = client.get(
        "/api/experiments/" + session + "/best-pt?run_name=missing")

    assert resp.status_code == 404
    assert resp.json()["error_code"] == "RUN_DIR_UNAVAILABLE"


def test_run_location_shows_both_spellings_and_browse_is_bounded(
        service, tmp_path, monkeypatch):
    run_dir = _make_run(tmp_path, "train1")
    (run_dir / "plots").mkdir()
    (run_dir / "plots" / "curve.png").write_bytes(b"png")
    _index(service, run_dir)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {
        str((tmp_path / "detect").resolve()): "/srv/auto-tune/detect",
    })
    client = TestClient(app_mod.app)
    base = "/api/experiments/manual:00000000-0000-4000-8000-000000000001"

    location = client.get(base + "/run-location").json()
    assert location["container_path"] == str(run_dir.resolve())
    assert location["server_path"].startswith("/srv/auto-tune/detect/train1")

    listing = client.get(base + "/run-files").json()
    names = {entry["name"] for entry in listing["entries"]}
    assert {"weights", "plots", "results.csv"} <= names

    nested = client.get(base + "/run-files?path=plots").json()
    assert [entry["name"] for entry in nested["entries"]] == ["curve.png"]

    escaped = client.get(base + "/run-files?path=../")
    assert escaped.status_code == 400
    assert escaped.json()["error_code"] == "RUN_PATH_NOT_ALLOWED"


def test_without_mappings_browsing_still_works_and_no_server_path_is_guessed(
        service, tmp_path, monkeypatch):
    run_dir = _make_run(tmp_path, "train1")
    _index(service, run_dir)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {})
    client = TestClient(app_mod.app)
    base = "/api/experiments/manual:00000000-0000-4000-8000-000000000001"

    location = client.get(base + "/run-location")
    assert location.status_code == 200
    assert location.json()["server_path"] is None
    assert location.json()["container_path"] == str(run_dir.resolve())

    listing = client.get(base + "/run-files")
    assert listing.status_code == 200
    assert listing.json()["location"]["server_path"] is None
    assert {entry["name"] for entry in listing.json()["entries"]} >= {
        "weights", "results.csv"}


def test_nested_server_roots_with_spaces_and_chinese_are_joined_exactly(
        service, tmp_path, monkeypatch):
    run_dir = tmp_path / "detect" / "子 目录" / "train1"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"best")
    (run_dir / "args.yaml").write_text("epochs: 1\n", encoding="utf-8")
    (run_dir / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.5\n",
                                         encoding="utf-8")
    _index(service, run_dir)
    monkeypatch.setattr(app_mod, "_path_mappings", lambda: {
        str((tmp_path / "detect").resolve()): "/srv/数据 盘/auto-tune/detect",
    })
    client = TestClient(app_mod.app)
    base = "/api/experiments/manual:00000000-0000-4000-8000-000000000001"

    location = client.get(base + "/run-location").json()
    assert location["server_path"] == \
        "/srv/数据 盘/auto-tune/detect/子 目录/train1"

    listing = client.get(base + "/run-files").json()
    assert listing["location"]["server_path"] == location["server_path"]


def test_absolute_and_nul_paths_are_never_accepted(service, tmp_path):
    run_dir = _make_run(tmp_path, "train1")
    _index(service, run_dir)
    client = TestClient(app_mod.app)
    base = "/api/experiments/manual:00000000-0000-4000-8000-000000000001"

    for bad in ("/etc", "\\\\server\\share", "C:/Windows", "a%00b"):
        resp = client.get(base + "/run-files", params={"path": bad})
        assert resp.status_code == 400, bad
        assert resp.json()["error_code"] == "RUN_PATH_NOT_ALLOWED"


def _try_symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not permitted: {exc}")


def test_a_linked_weights_directory_cannot_escape_the_run(service, tmp_path):
    """A run-level ownership rule, not a broad allowed-root rule.

    ``weights`` pointing at another run inside the same allowed root is just as
    forbidden as one pointing outside: both would serve a weight this run did
    not produce.
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "best.pt").write_bytes(b"OUTSIDE")
    run_dir = _make_run(tmp_path, "train1", best=None)
    shutil.rmtree(run_dir / "weights")
    _try_symlink(outside, run_dir / "weights")
    _index(service, run_dir)
    client = TestClient(app_mod.app)

    status = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt-status")
    assert status.json()["available"] is False
    assert status.json()["reason_code"] == "BEST_PT_NOT_ALLOWED"

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt")
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "BEST_PT_NOT_ALLOWED"
    assert b"OUTSIDE" not in resp.content


def test_a_linked_weights_directory_cannot_point_at_another_allowed_run(
        service, tmp_path, monkeypatch):
    other = _make_run(tmp_path, "train_other", best=b"OTHER-RUN")
    run_dir = _make_run(tmp_path, "train1", best=None)
    shutil.rmtree(run_dir / "weights")
    _try_symlink(other / "weights", run_dir / "weights")
    _index(service, run_dir)
    # The broad input-safety root legitimately covers the other run; run-level
    # ownership must still refuse it.
    monkeypatch.setitem(app_mod.APP_CONFIG, "input_safety", {
        "allowed_roots": [str(tmp_path.resolve())]})
    client = TestClient(app_mod.app)

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt")

    assert resp.status_code == 404
    assert resp.json()["error_code"] == "BEST_PT_NOT_ALLOWED"
    assert b"OTHER-RUN" not in resp.content


def test_a_linked_best_pt_leaf_is_still_rejected(service, tmp_path):
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"OUTSIDE")
    run_dir = _make_run(tmp_path, "train1", best=None)
    _try_symlink(outside, run_dir / "weights" / "best.pt")
    _index(service, run_dir)
    client = TestClient(app_mod.app)

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt")

    assert resp.status_code == 404
    assert resp.json()["error_code"] == "BEST_PT_NOT_ALLOWED"


def test_run_name_format_is_validated(service, tmp_path):
    run_dir = _make_run(tmp_path, "train1")
    _index(service, run_dir)
    client = TestClient(app_mod.app)

    resp = client.get(
        "/api/experiments/manual:00000000-0000-4000-8000-000000000001/best-pt"
        "?run_name=../etc")

    assert resp.status_code == 422
    assert resp.json()["error_code"] == "INVALID_RUN_NAME"
