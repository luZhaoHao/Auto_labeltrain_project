"""项目编辑往返：含引号/符号的中文项目字段必须不被截断或注入。

根因背景：``single_page.html`` 的 Jinja 环境 ``autoescape=False``，项目字段若
直接写进 ``value="..."``，值里的双引号会在第一个引号处终止属性，浏览器读到
的输入框只剩引号前内容；保存时又把截断值写回 config.yaml。
"""

from __future__ import annotations

from html.parser import HTMLParser

import pytest

from auto_tune.ui import app as app_mod


# 覆盖双引号、单引号、& < > 与中文；检测目标/数据类型取自现场实际配置形态。
_PROJECT = {
    "name": "示例项目",
    "description": "示例描述，含\"双引号\"和'单引号'与 & <b>粗</b> 中文",
    "detection_target": "示例检测目标，如\"表面缺陷（划痕、破损、脏污）\"",
    "data_type": "示例数据类型，如\"工业相机拍摄的 RGB 图像\"",
    "data_yaml": "D:\\data\\项目\"x\\data.yaml",
    "model": "yolov8m.pt",
}


class _FieldCollector(HTMLParser):
    """按 id 收集 input.value / textarea 文本，模拟浏览器解析属性。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.values: dict[str, str] = {}
        self.textareas: dict[str, str] = {}
        self._open_textarea: str | None = None
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):  # noqa: D401 - parser hook
        attributes = dict(attrs)
        element_id = attributes.get("id")
        if tag == "input" and element_id:
            self.values[element_id] = attributes.get("value", "")
        elif tag == "textarea" and element_id:
            self._open_textarea = element_id
            self._buffer = []

    def handle_data(self, data):
        if self._open_textarea is not None:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "textarea" and self._open_textarea is not None:
            self.textareas[self._open_textarea] = "".join(self._buffer)
            self._open_textarea = None


def _parse(html: str) -> _FieldCollector:
    collector = _FieldCollector()
    collector.feed(html)
    collector.close()
    return collector


def _render(project: dict) -> str:
    template = app_mod._jinja_env.get_template("single_page.html")
    return template.render(
        _=lambda s: s,
        current_lang="zh",
        experiment_labels={},
        active_page="dashboard",
        experiment_history=[],
        experiment_history_source="sqlite",
        experiment_index_warning=None,
        dataset_index=[],
        tuning_history=[],
        dataset=None,
        training=None,
        project=project,
        latest_suggestion=None,
        current_args=None,
        dataset_analyzer_config={},
        training_config={},
        llm_analysis=None,
        vision_analysis=None,
        latest_dataset=None,
        ai_config={},
        csrf_token="",
    )


def test_project_inputs_preserve_quote_bearing_values():
    fields = _parse(_render(_PROJECT))
    assert fields.values["projNameInput"] == _PROJECT["name"]
    assert fields.values["projDescInput"] == _PROJECT["description"]
    assert fields.values["projTargetInput"] == _PROJECT["detection_target"]
    assert fields.values["projDataTypeInput"] == _PROJECT["data_type"]
    assert fields.values["projDataYamlInput"] == _PROJECT["data_yaml"]
    assert fields.values["projModelInput"] == _PROJECT["model"]
    assert fields.textareas["projDescTableInput"] == _PROJECT["description"]


def test_project_display_text_is_escaped_not_injected():
    import markupsafe

    html = _render(_PROJECT)
    for value in (
        _PROJECT["description"],
        _PROJECT["detection_target"],
        _PROJECT["data_type"],
    ):
        # 展示区（文本上下文）必须呈现转义后的真实值。
        assert str(markupsafe.escape(value)) in html
    # 标签注入失效：字段值里的 <b> 不能作为真实标签出现在页面中。
    assert "<b>粗</b>" not in html
    assert "&lt;b&gt;" in html


def test_project_edit_roundtrip_via_http_keeps_other_fields(tmp_path, monkeypatch):
    """只改项目名保存后，其余含引号字段原样回写并再次正确渲染。"""
    import yaml

    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump({"project": dict(_PROJECT)}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(app_mod, "config_path", config_file)
    monkeypatch.setattr(app_mod, "APP_CONFIG", app_mod._load_public_config())
    app_mod._invalidate_cache("")

    from fastapi.testclient import TestClient

    client = TestClient(app_mod.app)

    # 保存前页面：浏览器解析出的输入值必须等于真实值。
    before = _parse(client.get("/").text)
    assert before.values["projTargetInput"] == _PROJECT["detection_target"]
    assert before.values["projDataTypeInput"] == _PROJECT["data_type"]

    # 模拟“只改项目名”：其余字段使用页面上读到的值原样提交。
    body = {
        "name": "改名后的项目",
        "description": before.values["projDescInput"],
        "detection_target": before.values["projTargetInput"],
        "data_type": before.values["projDataTypeInput"],
        "data_yaml": before.values["projDataYamlInput"],
        "model": before.values["projModelInput"],
    }
    resp = client.put("/api/project", json=body)
    assert resp.status_code == 200, resp.text
    assert resp.json().get("status") == "success"

    # 保存后磁盘与再次渲染都必须保持真实值。
    saved = yaml.safe_load(config_file.read_text(encoding="utf-8"))["project"]
    assert saved["name"] == "改名后的项目"
    for key in ("description", "detection_target", "data_type", "data_yaml", "model"):
        assert saved[key] == _PROJECT[key], (key, saved.get(key))

    after = _parse(client.get("/").text)
    assert after.values["projNameInput"] == "改名后的项目"
    assert after.values["projTargetInput"] == _PROJECT["detection_target"]
    assert after.values["projDataTypeInput"] == _PROJECT["data_type"]
    assert after.textareas["projDescTableInput"] == _PROJECT["description"]
