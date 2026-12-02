"""Resolve a dataset's class names from ``data.yaml`` or ``classes.txt``.

The same resolution feeds Module A analysis and snapshot creation, so the
classes a report talks about are exactly the classes the training snapshot
contains. ``data.yaml`` is authoritative when it defines ``names``; a
``classes.txt`` beside it is accepted only when it says the same thing. A
conflict is refused explicitly instead of silently choosing one of them.

``classes.txt`` has one class per line and the line number (1-based) is the
class id (0-based). Blank lines are never removed: an empty line in the middle
would shift every later id, so it is a validation error. The source directory
is only read; nothing in this module writes anywhere.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_DATA_YAML_NAMES = ("data.yaml", "data.yml")
_CLASSES_TXT_NAME = "classes.txt"

_DECIMAL_ID = re.compile(r"[0-9]+")


class _NoDuplicateSafeLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys instead of overwriting."""


def _construct_mapping_no_duplicates(loader, node, deep=False):
    if not isinstance(node, yaml.MappingNode):
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID", "data.yaml 必须是映射")
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise DatasetClassError(
                "DATASET_CLASSES_INVALID", "data.yaml 存在不可哈希的键") from exc
        if duplicate:
            raise DatasetClassError(
                "DATASET_CLASSES_INVALID",
                f"data.yaml 存在重复键，不能静默覆盖: {key!r}",
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_NoDuplicateSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_no_duplicates,
)


def _class_id(raw_id: Any, source_name: str) -> int:
    """A real integer id or a plain decimal string; never a coerced number."""
    if isinstance(raw_id, bool):
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID", f"{source_name} 的类别 ID 不合法")
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, str) and _DECIMAL_ID.fullmatch(raw_id):
        return int(raw_id)
    # 0.5, 1.0, inf/nan, "+1", " 1", "1 ", "0x1", None ... are all refused.
    raise DatasetClassError(
        "DATASET_CLASSES_INVALID", f"{source_name} 的类别 ID 必须是整数")


class DatasetClassError(ValueError):
    """Stable, display-safe class-source error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DatasetClassSource:
    """The resolved class mapping and where it came from."""

    class_names: dict[int, str]
    data_yaml: dict[str, Any]
    config_dir: Path
    data_yaml_path: Path | None
    classes_txt_path: Path | None
    source_kind: str

    def public(self) -> dict:
        return {
            "source_kind": self.source_kind,
            "class_count": len(self.class_names),
            "data_yaml_path": str(self.data_yaml_path) if self.data_yaml_path else None,
            "classes_txt_path": str(self.classes_txt_path) if self.classes_txt_path else None,
        }


def _read_text(path: Path, *, label: str) -> str:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DatasetClassError(
            "DATASET_CLASSES_UNREADABLE",
            f"{label} 无法读取: {path}",
        ) from exc
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetClassError(
            "DATASET_CLASSES_ENCODING",
            f"{label} 必须使用 UTF-8 编码: {path.name}",
        ) from exc


def _yaml_candidates(source_dir: Path, registered_yaml: str | None) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = str(path.resolve(strict=False)).lower()
        if key not in seen:
            seen.add(key)
            candidates.append(path)

    if registered_yaml:
        add(Path(registered_yaml))
    for name in _DATA_YAML_NAMES:
        add(source_dir / name)
    for name in _DATA_YAML_NAMES:
        for path in sorted(source_dir.rglob(name)):
            if path.is_file():
                add(path)
    return candidates


def _normalise_names(raw: Any, source_name: str) -> dict[int, str] | None:
    """Validate ``names`` and return a contiguous ``{id: name}`` mapping."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        items: list[tuple[Any, Any]] = list(raw.items())
    elif isinstance(raw, list):
        items = list(enumerate(raw))
    else:
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID",
            f"{source_name} 的 names 必须是类别列表或映射",
        )

    names: dict[int, str] = {}
    for raw_id, raw_name in items:
        class_id = _class_id(raw_id, source_name)
        if class_id < 0 or class_id in names:
            raise DatasetClassError(
                "DATASET_CLASSES_INVALID", f"{source_name} 的类别 ID 重复或为负数")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise DatasetClassError(
                "DATASET_CLASSES_EMPTY", f"{source_name} 存在空类别名")
        names[class_id] = raw_name.strip()

    if not names:
        raise DatasetClassError(
            "DATASET_CLASSES_EMPTY", f"{source_name} 未定义任何类别")
    if sorted(names) != list(range(len(names))):
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID",
            f"{source_name} 的类别 ID 必须从 0 连续编号",
        )
    return names


def _read_data_yaml(path: Path) -> tuple[dict[str, Any], dict[int, str] | None]:
    text = _read_text(path, label="data.yaml")
    try:
        data = yaml.load(text, Loader=_NoDuplicateSafeLoader)
    except yaml.YAMLError as exc:
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID", f"data.yaml 不是合法的 YAML: {path.name}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID", f"data.yaml 必须是映射: {path.name}")

    names = _normalise_names(data.get("names"), "data.yaml")
    if names is not None:
        nc = data.get("nc")
        if nc is not None and (
                isinstance(nc, bool) or not isinstance(nc, int) or nc != len(names)):
            raise DatasetClassError(
                "DATASET_CLASSES_INVALID",
                f"data.yaml 的 nc 与 names 数量不一致: {path.name}",
            )
        data["names"] = dict(names)
        data.setdefault("nc", len(names))
    return data, names


def _classes_txt_candidates(source_dir: Path, config_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()
    for base in (config_dir, source_dir):
        path = base / _CLASSES_TXT_NAME
        key = str(path.resolve(strict=False)).lower()
        if key not in seen:
            seen.add(key)
            candidates.append(path)
    return candidates


def _read_classes_txt(path: Path) -> dict[int, str]:
    text = _read_text(path, label="classes.txt")
    if "\x00" in text:
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID", "classes.txt 包含 NUL 字符")
    lines = text.splitlines()
    if not lines:
        raise DatasetClassError("DATASET_CLASSES_EMPTY", "classes.txt 是空文件")
    names: dict[int, str] = {}
    for index, line in enumerate(lines):
        name = line.strip()
        if not name:
            # Never skip: dropping line N would renumber every later class.
            raise DatasetClassError(
                "DATASET_CLASSES_EMPTY",
                f"classes.txt 第 {index + 1} 行为空；空行会导致类别 ID 重排",
            )
        names[index] = name
    return names


def resolve_dataset_class_source(
    source_dir: str | Path,
    *,
    registered_yaml: str | None = None,
) -> DatasetClassSource:
    """Resolve class names and the dataset config directory for ``source_dir``.

    ``registered_yaml`` is an optional previously recorded ``data.yaml`` path
    (``latest_dataset.json``); it is preferred when it still exists. Raises
    :class:`DatasetClassError` for an empty/invalid/conflicting definition.
    """
    source = Path(source_dir)
    if not source.is_dir():
        raise DatasetClassError(
            "DATASET_CLASSES_INVALID", f"数据集目录不存在: {source}")

    data_yaml_path: Path | None = None
    data_yaml: dict[str, Any] = {}
    yaml_names: dict[int, str] | None = None
    for candidate in _yaml_candidates(source, registered_yaml):
        if not candidate.is_file():
            continue
        data_yaml_path = candidate
        data_yaml, yaml_names = _read_data_yaml(candidate)
        break

    config_dir = data_yaml_path.parent if data_yaml_path is not None else source
    classes_txt_path: Path | None = None
    txt_names: dict[int, str] | None = None
    for candidate in _classes_txt_candidates(source, config_dir):
        if candidate.is_file():
            classes_txt_path = candidate
            txt_names = _read_classes_txt(candidate)
            break

    if yaml_names is not None and txt_names is not None and yaml_names != txt_names:
        differing = sorted(
            set(yaml_names) | set(txt_names),
            key=lambda key: (key, yaml_names.get(key), txt_names.get(key)),
        )
        details = ", ".join(
            f"{key}: data.yaml={yaml_names.get(key)!r} / classes.txt={txt_names.get(key)!r}"
            for key in differing
            if yaml_names.get(key) != txt_names.get(key)
        )
        raise DatasetClassError(
            "DATASET_CLASSES_CONFLICT",
            "data.yaml 与 classes.txt 的类别定义冲突（不自动选择其一）: " + details,
        )

    class_names = yaml_names if yaml_names is not None else txt_names
    if class_names is None:
        raise DatasetClassError(
            "DATASET_CLASSES_MISSING",
            "找不到 data.yaml 的 names 或 classes.txt，无法确定类别映射",
        )

    data_yaml = dict(data_yaml)
    data_yaml["names"] = dict(class_names)
    data_yaml.setdefault("nc", len(class_names))
    source_kind = "data.yaml" if yaml_names is not None else "classes.txt"
    return DatasetClassSource(
        class_names=class_names,
        data_yaml=data_yaml,
        config_dir=config_dir,
        data_yaml_path=data_yaml_path,
        classes_txt_path=classes_txt_path,
        source_kind=source_kind,
    )
