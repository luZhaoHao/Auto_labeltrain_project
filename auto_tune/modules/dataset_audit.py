"""Read-only dataset audit equivalent to ultralytics 8.3.253.

The locked ``ultralytics.data.utils.verify_image_label`` is the authority for
"which samples would training skip". It is not safe to call on customer data:
a JPEG whose end-of-image marker is missing is silently repaired *and written
back* by that function. This module reproduces the same accept/reject rules
without ever writing to the source, and is verified against the real locked
implementation by differential tests.

Scope is Detect (``keypoint=False``, ``single_cls=False``) — the only task this
project supports. A rejected image excludes the whole image *and* its label;
duplicate label rows are reported (and de-duplicated by training) but do not
reject the image.
"""

from __future__ import annotations

import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

RULES_VERSION = "ultralytics==8.3.253"

# Frozen copy of ultralytics 8.3.253 IMG_FORMATS; kept local so importing the
# audit never pulls torch/ultralytics into the web process.
OFFICIAL_IMG_FORMATS = frozenset({
    "bmp", "dng", "heic", "jpeg", "jpg", "mpo", "pfm", "png", "tif", "tiff", "webp",
})

SCRATCH_SAFE_IMAGE_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
})


class DatasetAuditError(ValueError):
    """A source-level problem that prevents auditing the dataset at all."""


@dataclass(frozen=True)
class SampleAudit:
    """Audit result for one image/label pair."""

    relative_image: str
    relative_label: str | None
    ok: bool
    reason_code: str | None = None
    reason: str | None = None
    line: int | None = None
    duplicate_rows: int = 0
    is_background: bool = False
    image_width: int | None = None
    image_height: int | None = None
    label_found: bool = False

    def public_skip(self) -> dict:
        """Internal/audit projection; never the end-user summary."""
        return {
            "image": self.relative_image,
            "label": self.relative_label,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "line": self.line,
        }


@dataclass(frozen=True)
class DatasetAudit:
    """Audit result for a whole dataset directory."""

    layout: str
    total_images: int
    usable_images: int
    skipped_images: int
    background_images: int
    duplicate_rows: int
    samples: tuple[SampleAudit, ...]
    rules_version: str = RULES_VERSION

    def skipped_relative_images(self) -> frozenset[str]:
        return frozenset(s.relative_image for s in self.samples if not s.ok)

    def skipped_details(self) -> list[dict]:
        return [s.public_skip() for s in self.samples if not s.ok]

    def summary(self) -> dict:
        return {
            "rules_version": self.rules_version,
            "layout": self.layout,
            "total_images": self.total_images,
            "usable_images": self.usable_images,
            "skipped_images": self.skipped_images,
            "background_images": self.background_images,
            "duplicate_rows": self.duplicate_rows,
        }


def _is_reparse_point(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    if os.name == "nt":
        return bool(st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return stat.S_ISLNK(st.st_mode)


def _reject_reparse_up_to(path: Path, root: Path) -> None:
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise DatasetAuditError(f"path escapes source root: {path}") from exc
    current = root
    for part in rel.parts:
        current = current / part
        if _is_reparse_point(current):
            raise DatasetAuditError(f"reparse point not allowed: {current}")


def walk_images(base: Path, root: Path, split: str | None) -> list[tuple[Path, str | None]]:
    """Supported images under ``base``, sorted by canonical relative path."""
    found: list[tuple[Path, str | None]] = []
    for dirpath, _dirnames, filenames in os.walk(base, followlinks=False):
        dir_path = Path(dirpath)
        if _is_reparse_point(dir_path):
            raise DatasetAuditError(f"reparse point not allowed: {dir_path}")
        for name in filenames:
            candidate = dir_path / name
            if candidate.suffix.lower() in SCRATCH_SAFE_IMAGE_EXTENSIONS:
                found.append((candidate, split))
    found.sort(key=lambda item: item[0].relative_to(root).as_posix())
    return found


def find_label_for_image(image_path: Path, root: Path) -> tuple[Path | None, str | None]:
    """Same-stem ``.txt`` beside the image, or the mirrored ``labels/`` path."""
    rel = image_path.relative_to(root)
    parts = rel.parts
    candidates: list[Path] = []
    same_dir = image_path.with_suffix(".txt")
    if same_dir.exists():
        candidates.append(same_dir)
    if len(parts) >= 2 and parts[0] == "images":
        mirrored = root / "labels" / Path(*parts[1:]).with_suffix(".txt")
        if mirrored.exists():
            candidates.append(mirrored)
    if len(candidates) > 1:
        raise DatasetAuditError(f"ambiguous label candidates for {image_path}")
    if not candidates:
        return None, None
    label_path = candidates[0]
    return label_path, label_path.relative_to(root).as_posix()


def _exif_size(img: Image.Image) -> tuple[int, int]:
    size = img.size
    try:
        exif = img.getexif()
        if exif:
            rotation = exif.get(274, None)
            if rotation in {6, 8}:
                size = (size[1], size[0])
    except Exception:
        pass
    return size


def _segments2boxes(segments: list[np.ndarray]) -> np.ndarray:
    """Exact copy of ultralytics.utils.ops.segments2boxes (xyxy -> xywh)."""
    boxes = []
    for s in segments:
        x, y = s.T
        boxes.append([x.min(), y.min(), x.max(), y.max()])
    raw = np.array(boxes)
    out = np.empty_like(raw)
    out[..., 0] = (raw[..., 0] + raw[..., 2]) / 2
    out[..., 1] = (raw[..., 1] + raw[..., 3]) / 2
    out[..., 2] = raw[..., 2] - raw[..., 0]
    out[..., 3] = raw[..., 3] - raw[..., 1]
    return out


def _reject(reason_code: str, reason: str, line: int | None = None,
            width=None, height=None, label_found=False) -> SampleAudit:
    return SampleAudit(
        relative_image="", relative_label=None, ok=False,
        reason_code=reason_code, reason=reason, line=line,
        image_width=width, image_height=height, label_found=label_found,
    )


def _label_lines(raw: str) -> tuple[list[list[str]], list[int]]:
    """Rows and their 1-based source line numbers, mirroring the official filter.

    The official code does ``f.read().strip().splitlines()`` and keeps every
    line whose raw length is non-zero. A whitespace-only interior line therefore
    survives as an empty token list and makes the numeric array ragged (the
    official function then treats the pair as corrupt). Line numbers are kept
    best-effort for internal diagnostics.
    """
    stripped = raw.strip()
    rows = [line.split() for line in stripped.splitlines() if len(line)]
    numbers: list[int] = []
    for idx, line in enumerate(raw.splitlines(), 1):
        if line.strip():
            numbers.append(idx)
    if len(numbers) != len(rows):
        numbers = list(range(1, len(rows) + 1))
    return rows, numbers


def _diagnose(rows: list[list[str]], numbers: list[int], num_classes: int) -> tuple[str, str, int | None]:
    """Best-effort reason/line for an already-rejected label."""
    numeric: list[tuple[int, list[float]]] = []
    for line_no, row in zip(numbers, rows):
        try:
            numeric.append((line_no, [float(x) for x in row]))
        except (TypeError, ValueError):
            continue
    for line_no, values in numeric:
        if any(not math.isfinite(v) for v in values):
            return "LABEL_COORDINATE_OUT_OF_RANGE", "标签包含非有限数值", line_no
        if any(v > 1.01 for v in values[1:]):
            return "LABEL_COORDINATE_OUT_OF_RANGE", "标签坐标超出 [0,1] 容差", line_no
    for line_no, values in numeric:
        if any(v < -0.01 for v in values):
            return "LABEL_COORDINATE_OUT_OF_RANGE", "标签坐标低于 -0.01 容差", line_no
    for line_no, values in numeric:
        if values and values[0] >= num_classes:
            return "LABEL_CLASS_OUT_OF_RANGE", "标签类别超出数据集类别范围", line_no
    for line_no, row in zip(numbers, rows):
        if len(row) != 5:
            return "LABEL_COLUMNS", "标签列数不是 5（或无法解析）", line_no
    return "LABEL_PARSE", "标签无法按官方规则解析", None


def audit_image_label(image_path, label_path, num_classes: int) -> SampleAudit:
    """Audit one image/label pair exactly like ``verify_image_label``.

    ``label_path`` may be ``None`` or point at a missing file; a missing/empty
    label is a valid background image.
    """
    image_path = Path(image_path)
    width = height = None

    # --- Image (read-only; never repair/save) ---
    try:
        im = Image.open(str(image_path))
        im.verify()
        size = _exif_size(im)
        width, height = int(size[0]), int(size[1])
        if not (height > 9 and width > 9):
            return _reject("IMAGE_TOO_SMALL", "图片尺寸小于 10 像素", width=width, height=height)
        fmt = (im.format or "").lower()
        if fmt not in OFFICIAL_IMG_FORMATS:
            return _reject(
                "IMAGE_FORMAT_UNSUPPORTED", f"图片格式不受支持: {fmt or '未知'}",
                width=width, height=height)
        if fmt in {"jpg", "jpeg"}:
            try:
                with open(image_path, "rb") as fh:
                    fh.seek(-2, 2)
                    tail = fh.read()
            except OSError:
                tail = b""
            if tail != b"\xff\xd9":
                # Official code re-saves the decoded image (and fails if the
                # pixels cannot be fully decoded). Decode read-only to reach
                # the same accept/reject decision without writing.
                Image.open(str(image_path)).load()
    except Exception as exc:  # noqa: BLE001 - mirrors the official broad catch
        return _reject("IMAGE_CORRUPT", f"图片无法读取或已损坏: {type(exc).__name__}")

    # --- Label ---
    label_path = Path(label_path) if label_path is not None else None
    if label_path is None or not label_path.is_file():
        return SampleAudit(
            relative_image="", relative_label=None, ok=True,
            is_background=True, image_width=width, image_height=height,
            label_found=False,
        )

    try:
        raw = label_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return _reject("LABEL_ENCODING", "标签文件不是 UTF-8 编码",
                       width=width, height=height, label_found=True)
    except OSError as exc:
        return _reject("LABEL_UNREADABLE", f"标签无法读取: {type(exc).__name__}",
                       width=width, height=height, label_found=True)

    rows, numbers = _label_lines(raw)
    try:
        if any(len(row) > 6 for row in rows):
            classes = np.array([row[0] for row in rows], dtype=np.float32)
            segments = [np.array(row[1:], dtype=np.float32).reshape(-1, 2) for row in rows]
            converted = np.concatenate((classes.reshape(-1, 1), _segments2boxes(segments)), 1)
            matrix = np.array(converted, dtype=np.float32)
        else:
            matrix = np.array(rows, dtype=np.float32)
    except Exception:  # noqa: BLE001 - official broad catch
        code, reason, line = _diagnose(rows, numbers, num_classes)
        return _reject(code, reason, line=line, width=width, height=height, label_found=True)

    try:
        count = len(matrix)
    except TypeError:
        count = 0
    if count:
        if matrix.ndim != 2 or matrix.shape[1] != 5:
            return _reject("LABEL_COLUMNS", "标签列数不是 5，官方校验将跳过整张图片",
                           width=width, height=height, label_found=True)
        points = matrix[:, 1:]
        if not (points.max() <= 1.01):
            code, reason, line = _diagnose(rows, numbers, num_classes)
            return _reject(code, reason, line=line,
                           width=width, height=height, label_found=True)
        if not (matrix.min() >= -0.01):
            code, reason, line = _diagnose(rows, numbers, num_classes)
            return _reject(code, reason, line=line,
                           width=width, height=height, label_found=True)
        if not (matrix[:, 0].max() < num_classes):
            code, reason, line = _diagnose(rows, numbers, num_classes)
            return _reject(code, reason, line=line,
                           width=width, height=height, label_found=True)
        unique = np.unique(matrix, axis=0)
        duplicates = int(count - unique.shape[0])
        return SampleAudit(
            relative_image="", relative_label=None, ok=True,
            duplicate_rows=duplicates, is_background=False,
            image_width=width, image_height=height, label_found=True,
        )

    return SampleAudit(
        relative_image="", relative_label=None, ok=True, is_background=True,
        image_width=width, image_height=height, label_found=True,
    )


def scan_dataset_audit(source_dir, class_names: dict[int, str] | list | tuple) -> DatasetAudit:
    """Audit every supported image under ``source_dir``.

    Layout and label resolution match the snapshot service: ``images/train`` +
    ``images/val`` is presplit; anything else is walked recursively as flat.
    """
    source = Path(source_dir)
    if not source.exists():
        raise DatasetAuditError(f"source directory does not exist: {source}")
    if _is_reparse_point(source):
        raise DatasetAuditError(f"source directory is a reparse point: {source}")
    root = source.resolve(strict=True)
    if not root.is_dir():
        raise DatasetAuditError(f"source is not a directory: {source}")

    num_classes = len(class_names) if class_names is not None else 0
    has_train = (root / "images" / "train").is_dir()
    has_val = (root / "images" / "val").is_dir()
    layout = "presplit" if (has_train and has_val) else "flat"

    images: list[tuple[Path, str | None]] = []
    if layout == "presplit":
        for split in ("train", "val"):
            images.extend(walk_images(root / "images" / split, root, split))
    else:
        images = walk_images(root, root, None)

    samples: list[SampleAudit] = []
    for image_path, _split in images:
        _reject_reparse_up_to(image_path, root)
        label_path, relative_label = find_label_for_image(image_path, root)
        if label_path is not None:
            _reject_reparse_up_to(label_path, root)
        result = audit_image_label(image_path, label_path, num_classes)
        samples.append(SampleAudit(
            relative_image=image_path.relative_to(root).as_posix(),
            relative_label=relative_label,
            ok=result.ok,
            reason_code=result.reason_code,
            reason=result.reason,
            line=result.line,
            duplicate_rows=result.duplicate_rows,
            is_background=result.is_background,
            image_width=result.image_width,
            image_height=result.image_height,
            label_found=result.label_found,
        ))

    usable = sum(1 for s in samples if s.ok)
    skipped = len(samples) - usable
    background = sum(1 for s in samples if s.ok and s.is_background)
    duplicates = sum(s.duplicate_rows for s in samples)
    return DatasetAudit(
        layout=layout,
        total_images=len(samples),
        usable_images=usable,
        skipped_images=skipped,
        background_images=background,
        duplicate_rows=duplicates,
        samples=tuple(samples),
    )
