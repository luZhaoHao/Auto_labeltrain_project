"""Controlled purge of Ultralytics' writable derived label caches.

Ultralytics caches per-split labels as pickles (``labels/train.cache``,
``labels/val.cache``) and trusts a cache when its version and the
path/size hash of the label + image files match. Editing bboxes inside the
pickle therefore survives every deterministic label digest check while the
training process still reads the tampered boxes.

The only trustworthy input is the frozen label files themselves, so every
launch boundary removes these derived caches immediately before the training
process starts. Ultralytics then rebuilds them from the already-verified
labels. Exactly ``<root>/labels/train.cache`` and ``<root>/labels/val.cache``
are removed — never images, labels, or anything recursive — and a linked
cache, linked labels directory, linked root, or non-file at the cache path is
refused instead of followed.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Iterable

CACHE_SPLITS = ("train", "val")


class DerivedCacheError(Exception):
    """A derived cache cannot be safely rebuilt from the frozen labels."""


def _is_link_like(path: Path) -> bool:
    """True for symlinks, junctions, and other reparse points (dangling too)."""
    try:
        if os.path.islink(path):
            return True
    except OSError:
        pass
    try:
        st = path.lstat()
    except OSError:
        return False
    if os.name == "nt":
        attributes = getattr(st, "st_file_attributes", 0)
        return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return stat.S_ISLNK(st.st_mode)


def _require_real_dir(path: Path, what: str) -> None:
    if _is_link_like(path):
        raise DerivedCacheError(f"{what} is a link or reparse point: {path}")
    if not path.is_dir():
        raise DerivedCacheError(f"{what} is missing: {path}")


def purge_derived_dataset_caches(roots: Iterable[Path]) -> list[Path]:
    """Remove the two derived split caches for each frozen dataset root.

    ``roots`` are controlled dataset directories (a published snapshot root or
    a frozen exploration subset root). Only ``labels/train.cache`` and
    ``labels/val.cache`` are deleted; a missing cache is a no-op. Links or
    non-file entries at any relevant path are refused so nothing outside the
    controlled dataset can be touched.

    Returns the cache paths that were removed, in input/split order.
    """
    removed: list[Path] = []
    for raw in roots:
        root = Path(raw)
        _require_real_dir(root, "dataset cache root")

        labels_dir = root / "labels"
        if not labels_dir.exists() and not _is_link_like(labels_dir):
            continue
        _require_real_dir(labels_dir, "dataset labels directory")

        for split in CACHE_SPLITS:
            cache = labels_dir / f"{split}.cache"
            if not cache.exists() and not _is_link_like(cache):
                continue
            if _is_link_like(cache):
                raise DerivedCacheError(
                    f"derived cache is a link or reparse point: {cache}")
            if not cache.is_file():
                raise DerivedCacheError(
                    f"derived cache is not a regular file: {cache}")
            try:
                cache.unlink()
            except OSError as exc:
                raise DerivedCacheError(
                    f"cannot remove derived cache: {cache}") from exc
            removed.append(cache)
    return removed
