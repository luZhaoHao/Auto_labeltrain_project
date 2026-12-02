"""The shipped sanitized template must match the delivered customer defaults."""

from __future__ import annotations

from pathlib import Path

import yaml

_TEMPLATE = Path(__file__).resolve().parent.parent / "config.template.yaml"


def _template() -> dict:
    return yaml.safe_load(_TEMPLATE.read_text(encoding="utf-8"))


def test_vision_defaults_match_the_delivered_configuration():
    vision = _template()["vision"]

    assert vision["model"] == "qwen3-vl-plus"
    assert vision["error_crops_enabled"] is False


def test_ordinary_training_defaults_are_the_delivery_defaults():
    template = _template()
    training = template["training"]

    assert template["project"]["model"] == "yolov8m.pt"
    assert training["model"] == "yolov8m.pt"
    assert training["imgsz"] == 640
    assert training["default_epochs"] == 100
    assert training["batch"] == 16


def test_the_template_carries_no_credentials():
    vision = _template()["vision"]
    text = _TEMPLATE.read_text(encoding="utf-8")

    assert "api_key" not in vision
    assert "sk-" not in text
