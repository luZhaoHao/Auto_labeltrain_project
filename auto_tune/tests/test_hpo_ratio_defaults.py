"""HPO 5/25/640 + exploration-ratio defaults and execution wiring."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from auto_tune.modules.dataset_snapshot.service import create_dataset_snapshot
from auto_tune.modules.hpo.execution import _authoritative_effective
from auto_tune.modules.hpo.execution_models import ExecutionConfig
from auto_tune.modules.hpo.models import StudyConfig
from auto_tune.modules.hpo.service import HpoService
from auto_tune.ui import app as app_mod
from auto_tune.ui.hpo_api import CreateStudyConfig


def _image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color=(10, 40, 80)).save(path, format="PNG")


def _label(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")


def _snapshot(root: Path):
    source = root / "source"
    for idx in range(4):
        _image(source / "images" / "train" / f"t{idx}.png")
        _label(source / "labels" / "train" / f"t{idx}.txt",
               ["0 0.5 0.5 0.2 0.2"] if idx < 3 else ["1 0.5 0.5 0.2 0.2"])
    _image(source / "images" / "val" / "v0.png")
    _label(source / "labels" / "val" / "v0.txt", ["0 0.5 0.5 0.2 0.2"])
    return create_dataset_snapshot(source, root / "snapshots", 0.5, 42,
                                   {0: "OK", 1: "CQ"})


def _model(root: Path) -> Path:
    model = root / "yolov8n.pt"
    model.write_bytes(b"weights-fixture")
    return model


def test_search_defaults_are_5_trials_25_epochs_and_50_percent(monkeypatch, tmp_path):
    monkeypatch.setattr(app_mod, "APP_CONFIG", {
        "project": {}, "training": {}, "dataset_analyzer": {}})
    monkeypatch.chdir(tmp_path)
    payload = app_mod.build_hpo_defaults()
    assert payload["search"]["budget"] == 5
    assert payload["search"]["epochs"] == 25
    assert payload["search"]["train_ratio_percent"] == 50
    assert payload["search"]["imgsz"] == 640
    assert payload["formal_target"] == {
        "model": "yolov8m.pt", "epochs": 100, "imgsz": 640, "batch": 16,
        "device": payload["formal_target"]["device"],
    }


@pytest.mark.parametrize("value", [9, 101, 50.0, "50", True, None])
def test_create_config_rejects_invalid_ratio_on_the_server(value):
    with pytest.raises(ValidationError):
        CreateStudyConfig.model_validate({"train_ratio_percent": value})


@pytest.mark.parametrize("value", [10, 50, 100])
def test_create_config_accepts_integer_ratio(value):
    assert CreateStudyConfig.model_validate(
        {"train_ratio_percent": value}).train_ratio_percent == value


def test_old_config_without_ratio_defaults_to_full_train():
    config = StudyConfig.model_validate({
        "budget": 5, "epochs": 25, "seed": 42,
        "evaluation_mode": "comprehensive",
    })
    assert config.train_ratio_percent == 100


def _service(root: Path):
    return HpoService(root / "log" / "hpo" / "studies")


def test_study_with_ratio_50_freezes_subset_and_runs_use_it(tmp_path):
    snap = _snapshot(tmp_path)
    service = _service(tmp_path)
    config = StudyConfig(budget=2, epochs=1, seed=42, train_ratio_percent=50,
                         evaluation_mode="comprehensive")
    study = service.create_study(config, snapshot_dir=Path(snap.snapshot_path),
                                 model_path=_model(tmp_path))

    assert study.train_subset is not None
    assert study.train_subset.ratio_percent == 50
    assert study.train_subset.selected_count == 2
    assert study.train_subset.train_total == 4
    assert Path(study.train_subset.data_yaml_path).is_file()

    execution = ExecutionConfig(batch=2, imgsz=640, device="0",
                                timeout_seconds=120)
    trial = SimpleNamespace(candidate_params={
        "optimizer": "SGD", "lr0": 0.01, "lrf": 0.01,
        "momentum_sgd": 0.9, "weight_decay": 0.0005, "warmup_epochs": 0,
    })
    effective = _authoritative_effective(study, execution, trial)
    assert effective["data"] == study.train_subset.data_yaml_path
    assert effective["data"] != study.snapshot_binding.data_yaml_path


def test_ratio_100_study_keeps_the_full_snapshot(tmp_path):
    snap = _snapshot(tmp_path)
    service = _service(tmp_path)
    config = StudyConfig(budget=2, epochs=1, seed=42, train_ratio_percent=100,
                         evaluation_mode="comprehensive")
    study = service.create_study(config, snapshot_dir=Path(snap.snapshot_path),
                                 model_path=_model(tmp_path))
    assert study.train_subset is None
    execution = ExecutionConfig(batch=2, imgsz=640, device="0",
                                timeout_seconds=120)
    trial = SimpleNamespace(candidate_params={
        "optimizer": "SGD", "lr0": 0.01, "lrf": 0.01,
        "momentum_sgd": 0.9, "weight_decay": 0.0005, "warmup_epochs": 0,
    })
    effective = _authoritative_effective(study, execution, trial)
    assert effective["data"] == study.snapshot_binding.data_yaml_path
