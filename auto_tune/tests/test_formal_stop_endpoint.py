"""The unified stop endpoint is bound to one exact manual runtime identity."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from auto_tune.ui import app as app_mod

RUN_X = "manual:11111111-1111-4111-8111-111111111111"
RUN_Y = "manual:22222222-2222-4222-8222-222222222222"


class _FakeController:
    def __init__(self, run_id):
        self.run_id = run_id
        self.stop_calls = 0

    def request_stop(self):
        self.stop_calls += 1
        return True

    async def wait_done(self, timeout=20):
        return None

    def is_active(self):
        return True


class _FakeManager:
    def __init__(self, controller):
        self._controller = controller

    def active_manual(self):
        return self._controller


def _client():
    return TestClient(app_mod.app)


def test_stop_with_matching_run_id_stops_only_that_run(monkeypatch):
    controller = _FakeController(RUN_X)
    monkeypatch.setattr(app_mod, "_RUN_MANAGER", _FakeManager(controller))
    monkeypatch.setattr(
        app_mod, "read_run_state",
        lambda *a, **k: SimpleNamespace(status="cancelled", run_id=RUN_X))

    resp = _client().post("/api/training/stop", json={"run_id": RUN_X})

    assert resp.status_code == 200, resp.text
    assert controller.stop_calls == 1
    assert resp.json()["status_message"] == "cancelled"
    assert resp.json()["run_id"] == RUN_X


def test_stop_with_a_different_run_id_never_touches_the_active_run(monkeypatch):
    controller = _FakeController(RUN_X)
    monkeypatch.setattr(app_mod, "_RUN_MANAGER", _FakeManager(controller))

    resp = _client().post("/api/training/stop", json={"run_id": RUN_Y})

    assert resp.status_code == 409
    assert resp.json()["error_code"] == "RUN_ID_MISMATCH"
    assert controller.stop_calls == 0


def test_stop_rejects_a_malformed_run_id(monkeypatch):
    controller = _FakeController(RUN_X)
    monkeypatch.setattr(app_mod, "_RUN_MANAGER", _FakeManager(controller))

    resp = _client().post("/api/training/stop", json={"run_id": "manual:train1"})

    assert resp.status_code == 400
    assert resp.json()["error_code"] == "INVALID_RUN_ID"
    assert controller.stop_calls == 0


def test_terminal_state_only_answers_for_its_own_run_id(monkeypatch):
    monkeypatch.setattr(app_mod, "_RUN_MANAGER", _FakeManager(None))
    monkeypatch.setattr(
        app_mod, "read_run_state",
        lambda *a, **k: SimpleNamespace(status="completed", run_id=RUN_X))

    wrong = _client().post("/api/training/stop", json={"run_id": RUN_Y})
    assert wrong.status_code == 409
    assert wrong.json()["error_code"] == "RUN_ID_MISMATCH"

    right = _client().post("/api/training/stop", json={"run_id": RUN_X})
    assert right.status_code == 200
    assert right.json()["status_message"] == "completed"   # never shown as cancelled
