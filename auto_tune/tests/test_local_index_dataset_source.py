"""Same-content datasets must not overwrite the recorded historical source.

``dataset_id`` derives from ``snapshot:{snapshot_id}``, so two directories whose
images and labels are byte-identical share one snapshot. Registering the second
directory may reuse that snapshot, but it must not silently rewrite the source
name/path that earlier experiments are associated with.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from auto_tune.modules.local_index import LocalIndexConfig, LocalIndexService

SNAPSHOT_ID = "a" * 64


@pytest.fixture
def service(tmp_path):
    svc = LocalIndexService(LocalIndexConfig(
        database_path=tmp_path / "index.db",
        backup_dir=tmp_path / "backups",
    ))
    svc.initialize()
    return svc


def _register(svc, path: Path, *, display_name: str):
    return svc.index_dataset({
        "source_dataset_path": str(path),
        "dataset_path": str(path),
        "data_yaml_path": str(path / "data.yaml"),
        "snapshot_id": SNAPSHOT_ID,
        "snapshot_manifest_digest": "digest-" + SNAPSHOT_ID[:6],
        "snapshot_valid": True,
        "display_name": display_name,
    })


def _index_run(svc, dataset_id: str, run_id: str = "manual:00000000-0000-4000-8000-0000000000ab"):
    svc.index_experiment({
        "run_id": run_id,
        "run_name": "train1",
        "source": "manual",
        "status": "completed",
        "params": {"model": "yolov8m.pt"},
        "metrics": {"mAP50": 0.5},
        "artifacts": {},
    }, dataset_id=dataset_id)
    return run_id


def test_second_directory_with_the_same_content_keeps_the_original_source(
        service, tmp_path):
    first = tmp_path / "f12e_final"
    second = tmp_path / "classes-only"
    first.mkdir()
    second.mkdir()

    record = _register(service, first, display_name="f12e_final")
    run_id = _index_run(service, record.dataset_id)

    returned = _register(service, second, display_name="classes-only")

    assert returned.dataset_id == record.dataset_id
    assert returned.display_name == "f12e_final"
    assert returned.canonical_path == record.canonical_path

    listed = service.list_datasets()
    assert len(listed) == 1
    assert listed[0]["dataset_id"] == record.dataset_id
    assert listed[0]["display_name"] == "f12e_final"
    assert listed[0]["canonical_path"] == record.canonical_path

    detail = service.get_experiment_detail(run_id)
    assert detail is not None
    assert detail["dataset"]["display_name"] == "f12e_final"
    assert detail["dataset"]["snapshot_id"] == SNAPSHOT_ID


def test_reindexing_the_same_directory_still_updates_usage_facts(
        service, tmp_path):
    first = tmp_path / "f12e_final"
    first.mkdir()
    record = _register(service, first, display_name="f12e_final")

    returned = _register(service, first, display_name="f12e_final")
    assert returned.dataset_id == record.dataset_id
    assert len(service.list_datasets()) == 1


def test_different_content_still_creates_a_second_dataset(service, tmp_path):
    first = tmp_path / "f12e_final"
    second = tmp_path / "other"
    first.mkdir()
    second.mkdir()
    record = _register(service, first, display_name="f12e_final")

    other = service.index_dataset({
        "source_dataset_path": str(second),
        "dataset_path": str(second),
        "snapshot_id": "b" * 64,
        "snapshot_valid": True,
        "display_name": "other",
    })

    assert other.dataset_id != record.dataset_id
    assert {row["display_name"] for row in service.list_datasets()} == {
        "f12e_final", "other"}
