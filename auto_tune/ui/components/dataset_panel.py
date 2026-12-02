"""Module A dataset analysis display helpers."""
import json
import math
import os
from pathlib import Path


_REQUIRED_SECTIONS = (
    ("label_coverage", ("label_rate",)),
    ("image_quality", ("blur_ratio", "overexposure_ratio",
                       "underexposure_ratio", "low_snr_ratio")),
    ("bbox_analysis", ("tiny_bbox_ratio", "small_bbox_ratio",
                       "medium_bbox_ratio", "large_bbox_ratio")),
    ("class_balance", ("is_balanced", "imbalance_ratio")),
)


def _is_finite_number(value) -> bool:
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _report_is_usable(report: dict) -> bool:
    """Whether a stored success report has every field the SPA consumes.

    A report missing any required section is *unavailable*, never a quality-0
    or otherwise "valid" analysis. `spatial_bias`/`class_distribution` may be
    absent in old reports and are defaulted to empty maps (the template guards
    those blocks).
    """
    if not isinstance(report, dict):
        return False
    if not (_is_finite_number(report.get("total_images"))
            and _is_finite_number(report.get("total_annotations"))):
        return False
    for section, keys in _REQUIRED_SECTIONS:
        payload = report.get(section)
        if not isinstance(payload, dict):
            return False
        if any(key not in payload for key in keys):
            return False
    for section in ("image_quality", "bbox_analysis"):
        payload = report.get(section) or {}
        if any(not _is_finite_number(payload.get(key))
               for key in dict(_REQUIRED_SECTIONS)[section]):
            return False
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return False
    if not _is_finite_number(summary.get("dataset_quality_score")):
        return False
    return isinstance(summary.get("key_issues"), list)


def _unavailable(report: dict, message: str, code: str) -> dict:
    result = {"error": message, "error_code": code, "available": False}
    audit = report.get("label_audit") if isinstance(report, dict) else None
    if isinstance(audit, dict):
        result["label_audit"] = audit
    return result


def get_dataset_report(log_dir: str = "log") -> dict | None:
    """Load the most recent Module A dataset analysis report."""
    log_path = Path(log_dir)
    # Must match dataset_report_*.json, NOT latest_dataset.json
    ds_reports = sorted(log_path.glob("dataset_report_*.json"), key=os.path.getmtime)
    if not ds_reports:
        return None
    try:
        with open(ds_reports[-1], encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError):
        return {
            "error": "数据集报告无法读取，请重新分析数据集。",
            "error_code": "DATASET_REPORT_UNREADABLE",
        }
    if not isinstance(report, dict):
        return {
            "error": "数据集报告格式无效，请重新分析数据集。",
            "error_code": "DATASET_REPORT_INVALID",
        }
    return report


def format_dataset_summary(report: dict) -> dict:
    """Project a stored dataset report into a stable UI contract.

    Three outcomes exist and must never be confused:

    * ``error`` — the analysis itself failed (no images, unreadable report…);
    * ``available: False`` + ``error_code: DATASET_REPORT_UNAVAILABLE`` — an
      incomplete/corrupted success report. It is *not* rendered as quality 0 or
      as a normal analysis, and the stored report is never rewritten;
    * a fully typed success projection.

    The SPA template consumes only the last shape; the caller keeps the raw
    report and the task state untouched.
    """
    if not report or "error" in report:
        result = {"error": report.get("error", "No data") if report else "No data"}
        if report:
            if report.get("error_code"):
                result["error_code"] = report["error_code"]
            if isinstance(report.get("label_audit"), dict):
                result["label_audit"] = report["label_audit"]
        return result

    if not _report_is_usable(report):
        return _unavailable(
            report,
            "数据集报告不完整或不可用，请重新分析数据集。",
            "DATASET_REPORT_UNAVAILABLE",
        )

    spatial = report.get("spatial_bias")
    distribution = report.get("class_distribution")
    audit = report.get("label_audit")
    return {
        "available": True,
        "total_images": report.get("total_images"),
        "total_annotations": report.get("total_annotations"),
        "label_coverage": report["label_coverage"],
        "image_quality": report["image_quality"],
        "bbox_analysis": report["bbox_analysis"],
        "class_balance": report["class_balance"],
        "class_distribution": distribution if isinstance(distribution, dict) else {},
        "spatial_bias": spatial if isinstance(spatial, dict) else {},
        "summary": report["summary"],
        "label_audit": audit if isinstance(audit, dict) else {},
    }
