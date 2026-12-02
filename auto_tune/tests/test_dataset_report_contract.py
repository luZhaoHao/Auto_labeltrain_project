"""Incomplete/corrupted dataset reports must never break any SPA page."""

import copy

import pytest
from fastapi.testclient import TestClient

from auto_tune.ui import app as app_mod
from auto_tune.ui.components.dataset_panel import format_dataset_summary

_VALID_REPORT = {
    "total_images": 2,
    "total_annotations": 3,
    "label_coverage": {
        "total_images": 2, "with_labels": 2, "empty_labels": 0,
        "without_labels": 0, "label_rate": 1.0,
    },
    "image_quality": {
        "blur_ratio": 0.0, "overexposure_ratio": 0.0,
        "underexposure_ratio": 0.0, "low_snr_ratio": 0.0,
    },
    "bbox_analysis": {
        "tiny_bbox_ratio": 0.0, "small_bbox_ratio": 0.0,
        "medium_bbox_ratio": 0.0, "large_bbox_ratio": 1.0,
        "mean_area": 100.0, "area_std": 0.0,
    },
    "class_balance": {"is_balanced": True, "long_tail_classes": [],
                      "imbalance_ratio": 1.0},
    "class_distribution": {"OK": {"count": 3, "ratio": 1.0}},
    "spatial_bias": {"center_concentration_score": 0.0,
                     "edge_distribution_ratio": 0.0},
    "summary": {"dataset_quality_score": 0.9, "key_issues": []},
    "label_audit": {"total_images": 2, "usable_images": 2,
                    "skipped_images": 0},
}

_BAD_REPORTS = {
    "missing_summary": {"total_images": 1},
    "null_summary": {"total_images": 1, "summary": None},
    # summary present but every section the template consumes is missing
    "summary_only": {"total_images": 1,
                     "summary": {"dataset_quality_score": 0.9,
                                 "key_issues": []}},
    "wrong_score_type": {**_VALID_REPORT,
                         "summary": {"dataset_quality_score": "0.9",
                                     "key_issues": []}},
}


def _context(dataset):
    return dict(
        _=lambda s: s, current_lang="zh", active_page="dataset",
        dataset=dataset, project={}, training=None, tuning_history=[],
        experiment_history=[], dataset_index=[], training_config={},
        dataset_analyzer_config={}, ai_config={},
    )


@pytest.mark.parametrize("name", sorted(_BAD_REPORTS))
def test_unusable_report_is_explicitly_unavailable(name):
    report = copy.deepcopy(_BAD_REPORTS[name])
    summary = format_dataset_summary(report)
    assert summary.get("available") is False
    assert summary["error_code"] == "DATASET_REPORT_UNAVAILABLE"
    # Never fabricated as a valid quality score.
    assert "summary" not in summary
    # The input projection is read-only: the stored report is not rewritten.
    assert report == _BAD_REPORTS[name]


@pytest.mark.parametrize("name", sorted(_BAD_REPORTS))
def test_real_template_renders_bad_reports(name):
    """Both the formatter output and a raw partial dict must render."""
    report = copy.deepcopy(_BAD_REPORTS[name])
    template = app_mod._jinja_env.get_template("single_page.html")
    rendered = template.render(**_context(format_dataset_summary(report)))
    assert "Quality Score: 0" not in rendered
    # A raw partial dict is also consumed safely by the template boundary.
    template.render(**_context(report))


def test_valid_report_still_renders_the_analysis():
    template = app_mod._jinja_env.get_template("single_page.html")
    rendered = template.render(**_context(format_dataset_summary(copy.deepcopy(_VALID_REPORT))))
    assert "Quality Score" in rendered
    assert "0.9" in rendered


@pytest.mark.parametrize("name", sorted(_BAD_REPORTS))
def test_every_spa_page_survives_a_bad_report(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    bad = copy.deepcopy(_BAD_REPORTS[name])
    monkeypatch.setattr(app_mod, "get_dataset_report", lambda: bad)
    app_mod._invalidate_cache("load_data")
    client = TestClient(app_mod.app)
    for path in ("/", "/dataset", "/agent_suggestion",
                 "/training_monitor", "/history"):
        resp = client.get(path)
        assert resp.status_code == 200, (path, resp.text[:200])
    # The dataset page explicitly reports unavailability instead of a fake score.
    dataset_page = client.get("/dataset").text
    assert "Quality Score: 0" not in dataset_page
