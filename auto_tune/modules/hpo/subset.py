"""Deterministic, class-covering train-only subsets for HPO exploration.

Exploration subsampling never touches the source dataset or the published
snapshot. It materializes one derived dataset per study:

* ``images/train`` + ``labels/train``: hardlinks (copy fallback) of a fixed,
  class-covering selection from the snapshot's train split;
* ``data.yaml``: ``val`` points at the *full* snapshot val split, which is never
  subsampled or resampled;
* ``subset.json``: ratio, counts, seed, algorithm, source snapshot and the exact
  selected sample list, so the subset can be traced and reused on resume.

Selection rules (v1): target = nearest integer of ``train_total * ratio / 100``,
never below 1. Every class present in the full dataset must appear in the train
split; a greedy set cover first picks the fewest samples that cover all classes
(path tie-break), then a seeded shuffle fills the remaining slots. If the target
cannot cover every class, or a class has no train sample at all, the study is
refused with a stable HPO error instead of silently dropping a class or
changing the requested ratio.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath

import yaml

from ..dataset_snapshot.models import DatasetSnapshot
from .models import HpoError, SubsetBinding

SUBSET_SCHEMA = "hpo-subset-v1"
ALGORITHM = "class-cover-then-seeded-fill-v1"
SUBSET_FILE_NAME = "subset.json"


def _canonical_bytes(payload) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _manifest_digest(manifest: dict) -> str:
    payload = {k: v for k, v in manifest.items() if k != "manifest_digest"}
    return _sha256_bytes(_canonical_bytes(payload))


def _turn_into_int(value: str) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return None
    return int(number)


def _label_classes(label_path: Path | None) -> set[int]:
    """Class ids present in one snapshot label file (duplicates ignored)."""
    if label_path is None or not label_path.is_file():
        return set()
    classes: set[int] = set()
    try:
        text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return set()
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        class_id = _turn_into_int(parts[0])
        if class_id is not None and class_id >= 0:
            classes.add(class_id)
    return classes


def _class_names_from_yaml(data_yaml_path: Path) -> dict[int, str]:
    try:
        payload = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
        names = payload.get("names") or {}
        return {int(k): str(v) for k, v in names.items()}
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise HpoError("HPO_SUBSET_INVALID", "snapshot data.yaml is unreadable") from exc


def _target_count(train_total: int, ratio_percent: int) -> int:
    return max(1, min(train_total, int(round(train_total * ratio_percent / 100))))


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.urandom(6).hex()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


_HASH_CHUNK_SIZE = 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(_HASH_CHUNK_SIZE)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(str(path))))


def _is_link_like(path: Path) -> bool:
    from .storage import _is_reparse_point

    try:
        if os.path.islink(path):
            return True
    except OSError:
        pass
    try:
        return _is_reparse_point(Path(path))
    except OSError:
        return False


def _reject_link_chain(path: Path) -> None:
    from .storage import reject_link_chain

    reject_link_chain(Path(path), code="HPO_BINDING_MISMATCH")


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
        raise HpoError("HPO_SUBSET_IO_FAILED", "cannot materialize subset sample")


def _copy_verified(source: Path, destination: Path) -> None:
    """Copy a small file (labels) so a subset write can never reach the snapshot.

    Images stay hardlinks when possible (no large data copy), but labels are tiny
    and are copied: an in-place write to a hardlinked label would otherwise
    change the published snapshot too. Content is still re-verified by digest.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if (not destination.is_file()
            or destination.stat().st_size != source.stat().st_size):
        raise HpoError("HPO_SUBSET_IO_FAILED", "cannot materialize subset label")


def _read_manifest(subset_dir: Path) -> dict:
    manifest_path = subset_dir / SUBSET_FILE_NAME
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HpoError("HPO_SUBSET_INVALID", "subset manifest is unreadable") from exc
    if not isinstance(payload, dict):
        raise HpoError("HPO_SUBSET_INVALID", "subset manifest is not an object")
    if payload.get("schema_version") != SUBSET_SCHEMA:
        raise HpoError("HPO_SUBSET_INVALID", "unsupported subset schema")
    if payload.get("manifest_digest") != _manifest_digest(payload):
        raise HpoError("HPO_SUBSET_INVALID", "subset manifest digest mismatch")
    return payload


def _binding_from_manifest(manifest: dict, subset_dir: Path) -> SubsetBinding:
    return SubsetBinding(
        schema_version=SUBSET_SCHEMA,
        algorithm=ALGORITHM,
        subset_id=manifest["subset_id"],
        manifest_digest=manifest["manifest_digest"],
        ratio_percent=manifest["ratio_percent"],
        seed=manifest["seed"],
        source_snapshot_id=manifest["source_snapshot_id"],
        train_total=manifest["train_total"],
        selected_count=manifest["selected_count"],
        class_count=manifest["class_count"],
        class_coverage=manifest.get("class_coverage", {}),
        data_yaml_path=str(subset_dir / "data.yaml"),
        subset_path=str(subset_dir),
        source_snapshot_path=manifest.get("source_snapshot_path"),
        source_data_yaml_path=manifest.get("source_data_yaml_path"),
    )


def build_train_subset(
    snapshot: DatasetSnapshot,
    ratio_percent: int,
    seed: int,
    *,
    subset_root: Path,
    study_id: str,
) -> SubsetBinding | None:
    """Build or reuse the study's frozen train-only subset (``None`` at 100%)."""
    if type(ratio_percent) is not int or not (10 <= ratio_percent <= 100):
        raise HpoError("HPO_INVALID_CONFIG", "train_ratio_percent must be an integer 10..100")
    if type(seed) is not int or seed < 0:
        raise HpoError("HPO_INVALID_CONFIG", "seed must be a non-negative integer")
    if ratio_percent == 100:
        return None

    snapshot_path = Path(snapshot.snapshot_path)
    names = _class_names_from_yaml(Path(snapshot.data_yaml_path))
    expected_classes = set(names)
    train_samples = [s for s in snapshot.samples if s.split == "train"]
    if not train_samples:
        raise HpoError("HPO_SUBSET_EMPTY_TRAIN", "snapshot has no train samples")

    classes_by_image: dict[str, set[int]] = {}
    class_to_images: dict[int, list[str]] = defaultdict(list)
    sample_by_image = {s.snapshot_image: s for s in train_samples}
    for sample in train_samples:
        label_path = (
            snapshot_path / sample.snapshot_label
            if sample.snapshot_label is not None else None
        )
        classes = _label_classes(label_path)
        classes_by_image[sample.snapshot_image] = classes
        for class_id in classes:
            class_to_images[class_id].append(sample.snapshot_image)

    missing_in_train = sorted(expected_classes - set(class_to_images))
    if missing_in_train:
        raise HpoError(
            "HPO_SUBSET_CLASS_NOT_IN_TRAIN",
            "这些类别只出现在验证集，无法在训练子集中覆盖: "
            + ", ".join(str(c) for c in missing_in_train),
        )

    target = _target_count(len(train_samples), ratio_percent)

    # 1) Greedy class cover (fewest samples, deterministic path tie-break).
    selected: list[str] = []
    selected_set: set[str] = set()
    uncovered = set(expected_classes)
    while uncovered:
        best_image = None
        best_gain = 0
        for image in sorted(classes_by_image):
            gain = len(classes_by_image[image] & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_image = image
        if best_image is None or best_gain == 0:
            raise HpoError(
                "HPO_SUBSET_CLASS_NOT_IN_TRAIN",
                "训练集中无法覆盖全部类别",
            )
        selected.append(best_image)
        selected_set.add(best_image)
        uncovered -= classes_by_image[best_image]

    if len(selected) > target:
        raise HpoError(
            "HPO_SUBSET_TOO_SMALL_FOR_CLASS_COVERAGE",
            f"比例取整后仅 {target} 张，但覆盖 {len(expected_classes)} 个类别至少需要 "
            f"{len(selected)} 张；请提高探索数据比例。",
        )

    # 2) Seeded fill for the remaining slots (same for every trial of the study).
    remaining = [image for image in sorted(classes_by_image) if image not in selected_set]
    random.Random(seed).shuffle(remaining)
    selected.extend(remaining[: target - len(selected)])
    selected.sort()

    selected_payload = []
    for image in selected:
        sample = sample_by_image[image]
        selected_payload.append({
            "snapshot_image": image,
            "snapshot_label": sample.snapshot_label,
            "image_sha256": sample.image_sha256,
            "image_size": sample.image_size,
            "label_sha256": sample.label_sha256,
            "label_size": sample.label_size,
            "classes": sorted(classes_by_image[image]),
        })

    subset_id = _sha256_bytes(_canonical_bytes({
        "schema_version": SUBSET_SCHEMA,
        "algorithm": ALGORITHM,
        "source_snapshot_id": snapshot.snapshot_id,
        "ratio_percent": ratio_percent,
        "seed": seed,
        "train_total": len(train_samples),
        "selected": [
            {"snapshot_image": item["snapshot_image"],
             "image_sha256": item["image_sha256"]}
            for item in selected_payload
        ],
    }))

    subset_dir = Path(subset_root) / study_id / subset_id
    if subset_dir.exists():
        manifest = _read_manifest(subset_dir)
        if manifest.get("subset_id") != subset_id:
            raise HpoError("HPO_SUBSET_INVALID", "existing subset identity mismatch")
        binding = _binding_from_manifest(manifest, subset_dir)
        # A reused subset is re-verified against the frozen source before it is
        # handed back; a tampered YAML/sample is refused, never reused.
        validate_train_subset(
            binding,
            snapshot_path=snapshot_path,
            source_data_yaml_path=snapshot.data_yaml_path,
            verify_content=True,
        )
        return binding

    classes_count = {
        str(class_id): sum(
            1 for image in selected if class_id in classes_by_image[image])
        for class_id in sorted(expected_classes)
    }

    data_yaml = {
        "path": str(subset_dir.resolve()),
        "train": "images/train",
        "val": str((snapshot_path / "images" / "val").resolve()),
        "nc": len(names),
        "names": {k: names[k] for k in sorted(names)},
    }
    data_yaml_bytes = yaml.safe_dump(
        data_yaml, default_flow_style=False, allow_unicode=True,
        sort_keys=False).encode("utf-8")

    manifest = {
        "schema_version": SUBSET_SCHEMA,
        "algorithm": ALGORITHM,
        "subset_id": subset_id,
        "source_snapshot_id": snapshot.snapshot_id,
        "source_snapshot_path": str(snapshot_path.resolve()),
        "source_data_yaml_path": str(Path(snapshot.data_yaml_path).resolve()),
        "ratio_percent": ratio_percent,
        "seed": seed,
        "train_total": len(train_samples),
        "selected_count": len(selected),
        "class_count": len(expected_classes),
        "class_coverage": classes_count,
        "selected": selected_payload,
        "data_yaml_sha256": _sha256_bytes(data_yaml_bytes),
    }
    manifest["manifest_digest"] = _manifest_digest(manifest)

    subset_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = subset_dir.parent / f"{subset_id}.tmp-{os.urandom(8).hex()}"
    try:
        staging.mkdir()
        (staging / "images" / "train").mkdir(parents=True)
        (staging / "labels" / "train").mkdir(parents=True)
        for item in selected_payload:
            sample = sample_by_image[item["snapshot_image"]]
            image_name = PurePosixPath(sample.snapshot_image).name
            _link_or_copy(snapshot_path / sample.snapshot_image,
                          staging / "images" / "train" / image_name)
            if sample.snapshot_label is not None:
                label_name = PurePosixPath(sample.snapshot_label).name
                # Labels are copied (not hardlinked): a write through the subset
                # must never mutate the published snapshot label.
                _copy_verified(snapshot_path / sample.snapshot_label,
                               staging / "labels" / "train" / label_name)

        _write_bytes_atomic(staging / "data.yaml", data_yaml_bytes)
        _write_bytes_atomic(
            staging / SUBSET_FILE_NAME,
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        os.replace(staging, subset_dir)
    except HpoError:
        raise
    except OSError as exc:
        raise HpoError("HPO_SUBSET_IO_FAILED", "cannot materialize train subset") from exc

    return _binding_from_manifest(manifest, subset_dir)


def _load_yaml_mapping(path: Path, what: str) -> dict:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise HpoError("HPO_BINDING_MISMATCH", f"{what} is unreadable") from exc
    if not isinstance(payload, dict):
        raise HpoError("HPO_BINDING_MISMATCH", f"{what} is not an object")
    return payload


def _source_facts(source_data_yaml: Path) -> tuple[dict[int, str], Path]:
    """Names and the *full* val split path of the frozen source snapshot."""
    payload = _load_yaml_mapping(source_data_yaml, "snapshot data.yaml")
    names_raw = payload.get("names")
    if isinstance(names_raw, dict):
        try:
            names = {int(k): str(v) for k, v in names_raw.items()}
        except (TypeError, ValueError) as exc:
            raise HpoError("HPO_BINDING_MISMATCH", "snapshot names are invalid") from exc
    elif isinstance(names_raw, (list, tuple)):
        names = {idx: str(value) for idx, value in enumerate(names_raw)}
    else:
        raise HpoError("HPO_BINDING_MISMATCH", "snapshot names are missing")
    if not names:
        raise HpoError("HPO_BINDING_MISMATCH", "snapshot names are empty")
    val_raw = payload.get("val")
    if not isinstance(val_raw, str) or not val_raw:
        raise HpoError("HPO_BINDING_MISMATCH", "snapshot val is missing")
    val_path = Path(val_raw)
    if not val_path.is_absolute():
        val_path = Path(source_data_yaml).parent / val_path
    return names, val_path.resolve()


def _plain_file_names(directory: Path, what: str, *,
                      allow_cache: bool = False) -> list[str]:
    """Exact plain-file names in a derived dir; links/dirs are refused."""
    names: list[str] = []
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        raise HpoError("HPO_BINDING_MISMATCH", f"{what} is unreadable") from exc
    for entry in entries:
        if allow_cache and entry.suffix.lower() == ".cache" and entry.is_file():
            if _is_link_like(entry):
                raise HpoError("HPO_BINDING_MISMATCH", f"{what} contains a link")
            continue
        if _is_link_like(entry) or not entry.is_file():
            raise HpoError("HPO_BINDING_MISMATCH",
                           f"{what} contains an unexpected entry")
        names.append(entry.name)
    return sorted(names)


def validate_train_subset(binding: SubsetBinding, *,
                          snapshot_path=None,
                          source_data_yaml_path=None,
                          verify_content: bool = True) -> None:
    """Verify the frozen subset binding against itself and its source snapshot.

    The derived ``data.yaml`` is compared to the frozen source: ``path`` must
    resolve to this subset, ``train`` must be ``images/train`` inside it, ``val``
    must be the source snapshot's *full* val split, and ``nc``/``names`` must
    match the source exactly. The actual resolved train directories must contain
    exactly the frozen selected files (no extras, no links). When
    ``verify_content`` is true every selected image/label is hashed against the
    digest frozen in the manifest; reparse points and content changes are
    refused.

    ``snapshot_path``/``source_data_yaml_path`` are required when the binding
    predates the frozen source fields (old hpo-subset-v1 records). A binding
    whose source facts cannot be established is refused — never accepted by
    default.
    """
    subset_dir = Path(binding.subset_path)
    data_yaml_path = Path(binding.data_yaml_path)
    _reject_link_chain(subset_dir)
    if _is_link_like(subset_dir) or not subset_dir.is_dir():
        raise HpoError("HPO_BINDING_MISMATCH", "train subset is missing")
    if not data_yaml_path.is_file():
        raise HpoError("HPO_BINDING_MISMATCH", "train subset is missing")
    _reject_link_chain(data_yaml_path)
    if _is_link_like(data_yaml_path):
        raise HpoError("HPO_BINDING_MISMATCH", "train subset data.yaml is linked")
    if _norm(data_yaml_path.resolve()) != _norm((subset_dir / "data.yaml").resolve()):
        raise HpoError("HPO_BINDING_MISMATCH", "train subset data.yaml path changed")

    manifest = _read_manifest(subset_dir)
    if (manifest.get("subset_id") != binding.subset_id
            or manifest.get("manifest_digest") != binding.manifest_digest
            or manifest.get("source_snapshot_id") != binding.source_snapshot_id
            or manifest.get("ratio_percent") != binding.ratio_percent
            or manifest.get("train_total") != binding.train_total
            or manifest.get("selected_count") != binding.selected_count):
        raise HpoError("HPO_BINDING_MISMATCH", "train subset binding changed")

    snap_text = (str(snapshot_path) if snapshot_path is not None
                 else binding.source_snapshot_path
                 or manifest.get("source_snapshot_path"))
    src_yaml_text = (str(source_data_yaml_path)
                     if source_data_yaml_path is not None
                     else binding.source_data_yaml_path
                     or manifest.get("source_data_yaml_path"))
    if not snap_text or not src_yaml_text:
        raise HpoError(
            "HPO_BINDING_MISMATCH",
            "train subset source snapshot facts are unavailable")
    snapshot_dir = Path(snap_text)
    source_yaml = Path(src_yaml_text)
    if not snapshot_dir.is_dir() or not source_yaml.is_file():
        raise HpoError("HPO_BINDING_MISMATCH",
                       "train subset source snapshot is missing")

    source_names, source_val = _source_facts(source_yaml)
    if len(source_names) != binding.class_count:
        raise HpoError("HPO_BINDING_MISMATCH", "train subset class count changed")
    try:
        source_val.relative_to(snapshot_dir.resolve())
    except ValueError as exc:
        raise HpoError("HPO_BINDING_MISMATCH",
                       "source val escapes the snapshot") from exc
    _reject_link_chain(source_val)
    if _is_link_like(source_val) or not source_val.is_dir():
        raise HpoError("HPO_BINDING_MISMATCH", "source val split is missing")

    raw = data_yaml_path.read_bytes()
    recorded = manifest.get("data_yaml_sha256")
    if isinstance(recorded, str) and recorded != _sha256_bytes(raw):
        raise HpoError("HPO_BINDING_MISMATCH", "train subset data.yaml changed")
    payload = _load_yaml_mapping(data_yaml_path, "subset data.yaml")

    path_val = payload.get("path")
    if not isinstance(path_val, str) or not path_val:
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml path is missing")
    if ".." in Path(path_val).parts:
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml path escapes")
    yaml_root = Path(path_val)
    if not yaml_root.is_absolute():
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml path is not absolute")
    if _norm(yaml_root.resolve()) != _norm(subset_dir.resolve()):
        raise HpoError("HPO_BINDING_MISMATCH",
                       "subset data.yaml path points elsewhere")
    if payload.get("train") != "images/train":
        raise HpoError("HPO_BINDING_MISMATCH",
                       "subset data.yaml train is not images/train")

    train_dir = yaml_root / "images" / "train"
    if _norm(train_dir.resolve()) != _norm((subset_dir / "images" / "train").resolve()):
        raise HpoError("HPO_BINDING_MISMATCH",
                       "subset data.yaml train target changed")
    _reject_link_chain(train_dir)
    if _is_link_like(train_dir) or not train_dir.is_dir():
        raise HpoError("HPO_BINDING_MISMATCH", "subset train images are missing")

    val_val = payload.get("val")
    if not isinstance(val_val, str) or not val_val:
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml val is missing")
    if _norm(Path(val_val).resolve()) != _norm(source_val):
        raise HpoError("HPO_BINDING_MISMATCH",
                       "subset data.yaml val is not the full source val split")

    if payload.get("nc") != len(source_names):
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml nc changed")
    names_payload = payload.get("names")
    if not isinstance(names_payload, dict):
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml names changed")
    try:
        derived_names = {int(k): str(v) for k, v in names_payload.items()}
    except (TypeError, ValueError) as exc:
        raise HpoError("HPO_BINDING_MISMATCH",
                       "subset data.yaml names are invalid") from exc
    if derived_names != source_names:
        raise HpoError("HPO_BINDING_MISMATCH", "subset data.yaml names changed")

    selected = manifest.get("selected", [])
    if len(selected) != binding.selected_count:
        raise HpoError("HPO_BINDING_MISMATCH", "train subset sample list changed")
    expected_images = sorted(
        PurePosixPath(item["snapshot_image"]).name for item in selected)
    if _plain_file_names(train_dir, "subset train images") != expected_images:
        raise HpoError("HPO_BINDING_MISMATCH",
                       "train subset image list changed")

    labels_dir = subset_dir / "labels" / "train"
    _reject_link_chain(labels_dir)
    if _is_link_like(labels_dir) or not labels_dir.is_dir():
        raise HpoError("HPO_BINDING_MISMATCH", "subset train labels are missing")
    expected_labels = sorted(
        PurePosixPath(item["snapshot_label"]).name for item in selected
        if item.get("snapshot_label") is not None)
    # ultralytics writes ``labels/train.cache`` after the first trial; it is a
    # derived cache, not a selected sample.
    if _plain_file_names(labels_dir, "subset train labels",
                         allow_cache=True) != expected_labels:
        raise HpoError("HPO_BINDING_MISMATCH",
                       "train subset label list changed")

    for item in selected:
        name = PurePosixPath(item["snapshot_image"]).name
        image_path = train_dir / name
        if _is_link_like(image_path) or not image_path.is_file():
            raise HpoError("HPO_BINDING_MISMATCH", "train subset sample changed")
        if image_path.stat().st_size != item.get("image_size"):
            raise HpoError("HPO_BINDING_MISMATCH", "train subset sample changed")
        if verify_content and _sha256_file(image_path) != item.get("image_sha256"):
            raise HpoError("HPO_BINDING_MISMATCH",
                           "train subset sample content changed")
        if item.get("snapshot_label") is None:
            continue
        label_name = PurePosixPath(item["snapshot_label"]).name
        label_path = labels_dir / label_name
        if _is_link_like(label_path) or not label_path.is_file():
            raise HpoError("HPO_BINDING_MISMATCH", "train subset label changed")
        if label_path.stat().st_size != item.get("label_size"):
            raise HpoError("HPO_BINDING_MISMATCH", "train subset label changed")
        if verify_content and _sha256_file(label_path) != item.get("label_sha256"):
            raise HpoError("HPO_BINDING_MISMATCH",
                           "train subset label content changed")
