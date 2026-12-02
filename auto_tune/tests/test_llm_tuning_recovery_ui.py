"""5090 UI closeout A: LLM tuning scene recovery, executed as real browser logic.

The scenarios run the shipped ``single_page.html`` inline scripts and ``hpo.js``
inside ``tests/js/minidom.js``. They assert what the page really wrote into the
DOM and which requests it issued: a tab round trip keeps the stream, HPO never
steals the LLM run identity, a reload re-attaches read-only, and invalid stored
identifiers are discarded without starting anything.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

from auto_tune.ui import app as app_mod

_UI_DIR = Path(__file__).resolve().parent.parent / "ui"
_HARNESS = Path(__file__).resolve().parent / "js" / "minidom.js"

_NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(_NODE is None, reason="node is not available")

# The rendered page is only a function of this module's inputs; earlier tests in
# the same process may have replaced the application config or left a cached
# data snapshot behind. Snapshot the collection-time config and clear the cache
# for every test so ordering can never change the page under test.
_BASE_APP_CONFIG = copy.deepcopy(app_mod.APP_CONFIG)


@pytest.fixture(autouse=True)
def _isolated_page_state(monkeypatch):
    monkeypatch.setattr(app_mod, "APP_CONFIG", copy.deepcopy(_BASE_APP_CONFIG))
    app_mod._invalidate_cache("load_data")
    yield
    app_mod._invalidate_cache("load_data")


def _render_page(tmp_path) -> Path:
    from fastapi.testclient import TestClient

    from auto_tune.ui.app import app

    response = TestClient(app).get("/agent_suggestion")
    assert response.status_code == 200, response.text[:500]
    assert 'id="tuningForm"' in response.text, (
        "the rendered page must contain the tuning form; an error page would "
        "otherwise fail later as a null DOM element inside the scenario")
    page = tmp_path / "rendered_page.html"
    page.write_text(response.text, encoding="utf-8")
    return page


def _run_page(scenario: str, tmp_path) -> dict:
    result = subprocess.run(
        [_NODE, str(_HARNESS), scenario, str(_UI_DIR), str(_render_page(tmp_path))],
        capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert result.returncode == 0, (result.stdout or "") + (result.stderr or "")
    payload = json.loads(result.stdout)
    assert "error" not in payload, payload.get("error")
    return payload


def test_llm_tuning_survives_a_page_tab_round_trip(tmp_path):
    facts = _run_page("llm_scene_tab_roundtrip", tmp_path)

    assert "感知完成" in facts["before"]
    assert "感知完成" in facts["after"] and "决策完成" in facts["after"]
    assert facts["progressVisible"] is True
    assert facts["stopVisible"] is True
    assert facts["startRequests"] == 1, "switching tabs must not start a second run"
    assert facts["storedMode"] == "full"


def test_llm_tuning_survives_an_hpo_round_trip(tmp_path):
    facts = _run_page("llm_scene_hpo_roundtrip", tmp_path)

    # The late LLM event arrived while the HPO formal-training run owned the
    # shared monitor. It still belongs to the LLM card, not to the HPO run.
    assert "第一轮" in facts["llmLogWhileHpo"]
    assert "第二轮" in facts["llmLogWhileHpo"]
    assert facts["llmLogAfterReturn"] == facts["llmLogWhileHpo"]
    assert "HPO 正式训练日志" in facts["monitorLog"]
    assert "第二轮" not in facts["monitorLog"]
    assert facts["llmProgressVisible"] is True
    assert facts["startRequests"] == 1
    assert facts["storedMode"] == "full"


def test_a_reload_reattaches_read_only_and_renders_the_saved_result(tmp_path):
    facts = _run_page("llm_refresh_recovery", tmp_path)

    assert facts["streamUrl"] is not None
    assert "after_seq=0" in facts["streamUrl"]
    assert facts["statusText"].startswith("[完成]")
    assert "恢复后的日志" in facts["logText"]
    assert facts["bestVisible"] is True
    assert "train77" in facts["bestText"]
    assert "0.8000" in facts["bestText"]
    assert facts["saveTarget"] == "train77"
    assert facts["startRequests"] == 0, "recovery must never start training"
    assert facts["analysisRequests"] == [], (
        "recovery must never call an analysis-generation endpoint")
    assert facts["storedRun"].startswith("tuning:")
    assert facts["ptAsk"] and "best-pt-status" in facts["ptAsk"]
    assert "run_name=train77" in facts["ptAsk"]
    assert facts["ptEnabled"] is True
    assert facts["downloads"] and any(
        "best-pt?run_name=train77" in url for url in facts["downloads"])


def test_a_missing_best_pt_disables_the_download_and_explains(tmp_path):
    facts = _run_page("llm_best_pt_missing", tmp_path)

    assert facts["bestVisible"] is True
    assert facts["ptDisabled"] is True
    assert "best.pt" in facts["ptNote"]


def test_the_best_card_uses_the_current_run_identity_for_both_entries(tmp_path):
    facts = _run_page("llm_best_pt_identity", tmp_path)

    assert facts["ptEnabled"] is True
    assert any("best-pt?run_name=train9" in url for url in facts["downloads"])
    assert facts["browseEnabled"] is True
    browse_url = unquote(facts["browseUrl"] or "")
    assert "tuning:dddddddd-4444-4444-8444-444444444444" in browse_url
    assert "run_name=train9" in browse_url


def test_a_terminal_run_without_a_report_says_so_explicitly(tmp_path):
    facts = _run_page("llm_recovery_terminal_without_report", tmp_path)

    assert facts["statusText"].startswith("[完成]")
    assert facts["noteVisible"] is True
    assert "没有可查看的报告" in facts["noteText"]
    assert facts["bestVisible"] is False
    assert facts["startRequests"] == 0


def test_invalid_stored_identifiers_are_cleared_without_a_stream(tmp_path):
    facts = _run_page("llm_recovery_invalid", tmp_path)

    assert facts["mode"] == "dry_run"
    assert facts["storedMode"] in (None, "dry_run"), "the invalid mode must not survive"
    assert facts["storedRun"] is None
    assert facts["runStreamRequests"] == 0


def test_the_running_server_task_wins_over_a_stale_stored_id(tmp_path):
    facts = _run_page("llm_recovery_server_wins", tmp_path)

    live = "tuning:dddddddd-4444-4444-8444-444444444444"
    assert live in facts["streamUrl"].replace("%3A", ":")
    assert "服务器任务日志" in facts["logText"]
    assert facts["storedRun"] == live
    assert facts["startRequests"] == 0


def test_a_fresh_browser_without_storage_restores_the_completed_result(tmp_path):
    facts = _run_page("llm_recovery_completed_without_storage", tmp_path)

    run_id = "tuning:aaaaaaaa-2222-4222-8222-222222222222"
    assert facts["streamUrl"] is not None
    assert run_id in facts["streamUrl"].replace("%3A", ":")
    assert facts["statusText"].startswith("[完成]")
    assert facts["bestVisible"] is True
    assert "train_new" in facts["bestText"]
    assert "0.7500" in facts["bestText"]
    assert facts["saveTarget"] == "train_new"
    assert facts["storedRun"] == run_id
    assert facts["ptEnabled"] is True
    assert facts["browseEnabled"] is True
    assert any("best-pt?run_name=train_new" in url for url in facts["downloads"])
    browse_url = unquote(facts["browseUrl"] or "")
    assert run_id in browse_url
    assert "run_name=train_new" in browse_url
    assert facts["startRequests"] == 0, "recovery must never start training"
    assert facts["analysisRequests"] == [], (
        "recovery must never call an analysis-generation endpoint")


def test_a_stale_stored_id_does_not_hide_the_server_completed_result(tmp_path):
    facts = _run_page("llm_recovery_stale_storage_adopts_server_result", tmp_path)

    server_run = "tuning:bbbbbbbb-4444-4444-8444-444444444444"
    assert server_run in (facts["streamUrl"] or "").replace("%3A", ":")
    assert facts["storedRun"] == server_run
    assert facts["bestVisible"] is True
    assert "train_server" in facts["bestText"]
    assert facts["saveTarget"] == "train_server"
    assert facts["startRequests"] == 0


def test_a_background_completion_restores_without_any_stored_id(tmp_path):
    facts = _run_page("llm_recovery_background_completes_without_storage", tmp_path)

    run_id = "tuning:cccccccc-5555-4555-8555-555555555555"
    assert facts["statusText"].startswith("[完成]")
    assert facts["bestVisible"] is True
    assert "train_bg" in facts["bestText"]
    assert facts["saveTarget"] == "train_bg"
    assert facts["storedRun"] == run_id
    assert facts["startRequests"] == 0


def test_a_late_initial_status_reply_cannot_override_a_new_task(tmp_path):
    facts = _run_page("llm_recovery_late_status_cannot_override_new_task", tmp_path)

    new_run = "tuning:dddddddd-7777-4777-8777-777777777777"
    assert facts["initStatusPending"] is True
    assert "任务 B" in facts["statusText"]
    assert "任务 B" in facts["logText"]
    assert facts["bestVisible"] is False, "the superseded run's result must stay gone"
    assert facts["storedRun"] == new_run
    assert facts["startRequests"] == 1


def test_stopping_renders_the_server_terminal_not_a_local_guess(tmp_path):
    facts = _run_page("llm_stop_uses_server_terminal", tmp_path)

    assert "[已取消]" in facts["statusText"]
    assert "训练已取消" in facts["statusText"]
    assert facts["stopVisible"] is False
    assert facts["startVisible"] is True
    assert facts["stopRequests"] == 1


def test_a_failed_stop_post_keeps_monitoring_and_the_stop_entry(tmp_path):
    facts = _run_page("llm_stop_post_500_keeps_monitoring", tmp_path)

    assert "停止未确认" in facts["statusAfterFailure"]
    assert "失败后仍在监控" in facts["logAfterFailure"], "the stream must stay attached"
    assert facts["stopVisible"] is True
    assert facts["stopDisabled"] is False
    assert facts["refreshVisible"] is True, "a status-query entry must remain"
    assert facts["startVisible"] is False
    assert facts["startRequests"] == 1


def test_a_failed_status_query_keeps_monitoring_and_the_stop_entry(tmp_path):
    facts = _run_page("llm_stop_status_500_keeps_monitoring", tmp_path)

    assert facts["noteVisible"] is True
    assert "停止未确认" in facts["noteText"]
    assert "状态失败后仍在监控" in facts["logText"]
    assert facts["stopVisible"] is True
    assert facts["stopDisabled"] is False
    assert facts["refreshVisible"] is True
    assert facts["startVisible"] is False


def test_a_network_failure_keeps_monitoring_and_the_stop_entry(tmp_path):
    facts = _run_page("llm_stop_network_failure_keeps_monitoring", tmp_path)

    assert facts["noteVisible"] is True
    assert "停止未确认" in facts["noteText"]
    assert "网络失败后仍在监控" in facts["logText"]
    assert facts["stopVisible"] is True
    assert facts["stopDisabled"] is False
    assert facts["refreshVisible"] is True
    assert facts["startVisible"] is False


def test_a_still_running_server_restores_both_monitoring_and_the_stop_entry(tmp_path):
    facts = _run_page("llm_stop_running_reattaches_when_needed", tmp_path)

    assert facts["reattached"] is True, "a dead stream must be reconnected"
    assert "[已取消]" in facts["statusText"]
    assert "训练已取消" in facts["statusText"]
    assert facts["stopVisible"] is False
    assert facts["startVisible"] is True


def test_a_late_stop_reply_cannot_override_a_newer_task(tmp_path):
    facts = _run_page("llm_late_stop_response_does_not_override_new_task", tmp_path)

    assert "任务 B" in facts["afterB"]
    assert "已取消" not in facts["statusText"]
    assert facts["storedRun"].startswith("tuning:")
    assert facts["lateStatusAsked"] is False, (
        "the superseded stop flow must not query or project a terminal")
    assert facts["startRequests"] == 2
    # A's delayed EOF must not change B's control state.
    assert "任务 B" in facts["logText"]
    assert facts["stopVisible"] is True
    assert facts["startVisible"] is False


def test_a_new_task_clears_the_previous_result_ownership(tmp_path):
    facts = _run_page("llm_new_task_clears_old_result", tmp_path)

    assert facts["oldVisible"] is True
    assert facts["oldTarget"] == "train_old"
    assert facts["clearedOnAccept"] is True
    assert facts["clearedTarget"] is None
    assert facts["whileRunning"]["visible"] is False
    assert facts["whileRunning"]["target"] is None
    assert facts["afterFailure"]["visible"] is False
    assert facts["afterFailure"]["target"] is None
    assert facts["afterFailure"]["noteVisible"] is True


def test_a_rejected_start_keeps_the_previous_legal_context(tmp_path):
    facts = _run_page("llm_rejected_start_keeps_old_result", tmp_path)

    assert facts["bestVisible"] is True
    assert facts["saveTarget"] == "train_keep"
    assert "rejected" in facts["statusText"]


def test_a_rejected_second_start_keeps_the_running_monitor_and_stop_entry(tmp_path):
    facts = _run_page("llm_rejected_start_keeps_running_monitor", tmp_path)

    assert facts["afterReject"]["stopVisible"] is True
    assert facts["afterReject"]["startVisible"] is False
    assert "拒绝后仍在监控" in facts["logText"]
    assert facts["startRequests"] == 2


def test_a_late_eof_after_an_unconfirmed_stop_keeps_control_and_reattaches(tmp_path):
    facts = _run_page("llm_stop_failure_then_delayed_eof", tmp_path)

    after = facts["afterEof"]
    assert after["stopVisible"] is True, "EOF must not hide the stop entry"
    assert after["startVisible"] is False, "EOF is not a terminal; no new start"
    assert after["refreshVisible"] is True
    assert "停止未确认" in after["noteText"]
    assert after["statusText"].startswith("[连接中断]")
    assert facts["reattached"] is True
    assert "[已取消]" in facts["finalStatus"]
    assert facts["stopVisible"] is False
    assert facts["startVisible"] is True
    assert facts["startRequests"] == 1


def test_a_delayed_stream_network_error_behaves_like_eof(tmp_path):
    facts = _run_page("llm_stop_failure_then_delayed_network_error", tmp_path)

    after = facts["afterError"]
    assert after["stopVisible"] is True
    assert after["startVisible"] is False
    assert after["refreshVisible"] is True
    assert "socket reset" in after["logText"]
    assert "[已取消]" in facts["finalStatus"]
    assert facts["stopVisible"] is False
    assert facts["startVisible"] is True
    assert facts["startRequests"] == 1


def test_stop_accepted_but_running_then_stream_eof_reattaches(tmp_path):
    facts = _run_page("llm_stop_success_running_then_stream_eof", tmp_path)

    assert facts["afterEof"]["stopVisible"] is True
    assert facts["afterEof"]["startVisible"] is False
    assert facts["reattached"] is True
    assert "[完成]" in facts["finalStatus"]
    assert facts["stopVisible"] is False
    assert facts["startVisible"] is True
    assert facts["saveTarget"] == "train_eof"


@pytest.mark.parametrize("scenario", [
    "llm_stale_loss_query_network_failure",
    "llm_stale_loss_query_http_500",
    "llm_stale_loss_query_invalid_json",
])
def test_a_late_stream_loss_query_failure_cannot_touch_a_newer_task(tmp_path, scenario):
    facts = _run_page(scenario, tmp_path)

    assert facts["beforeLate"]["statusText"].startswith("[完成]")
    assert facts["beforeLate"]["startVisible"] is True
    assert facts["beforeLate"]["stopVisible"] is False
    assert facts["beforeLate"]["bestVisible"] is True
    # The superseded query's failure must be inert for run B.
    assert facts["statusText"].startswith("[完成]")
    assert facts["startVisible"] is True
    assert facts["stopVisible"] is False
    assert facts["bestVisible"] is True
    assert facts["saveTarget"] == "train_B"
    assert "train_B" in facts["noteText"] or facts["noteText"] == ""
    assert facts["startRequests"] == 2


def test_recovering_a_different_run_switches_result_ownership(tmp_path):
    facts = _run_page("llm_recovery_switches_result_ownership", tmp_path)

    assert facts["bestVisible"] is False
    assert facts["saveTarget"] is None
    assert "已恢复任务" in facts["logText"]
    assert "运行中" in facts["statusText"]
