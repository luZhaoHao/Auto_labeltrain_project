"""Operator ratio values survive real JS submission and the LLM API binding."""
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from auto_tune.tests.test_hpo_ui_behaviour import _run, _run_page


@pytest.mark.parametrize('ratio', [20, 37, 100])
def test_hpo_create_submits_the_displayed_ratio(ratio):
    facts = _run('ratio_hpo_' + str(ratio))
    assert facts['displayed'] == str(ratio)
    assert facts['request']['study_config']['train_ratio_percent'] == ratio
    assert facts['request']['study_config']['budget'] == 5
    assert facts['request']['study_config']['epochs'] == 20


@pytest.mark.parametrize('ratio', [20, 37, 100])
def test_llm_submit_uses_own_ratio_with_a_different_hpo_value(ratio, tmp_path, monkeypatch):
    from auto_tune.ui import app as app_mod

    # The real page renders its tuning controls only with a training context.
    # Do not depend on a prior test's cache or this workstation's saved reports.
    monkeypatch.setattr(app_mod, '_load_data', lambda: {
        'dataset': None, 'training': {'summary': {}, 'runs': {}},
        'project': {}, 'tuning_history': [], 'experiment_history': [],
        'experiment_history_source': 'sqlite', 'experiment_index_warning': None,
        'dataset_index': [], 'dataset_analyzer_config': {},
    })
    facts = _run_page('ratio_llm_' + str(ratio), tmp_path)
    assert facts['displayed'] == str(ratio)
    assert facts['request']['train_ratio_percent'] == ratio


@pytest.mark.parametrize('ratio,selected', [(20, 3), (37, 6), (100, 16)])
def test_llm_api_freezes_requested_ratio_and_keeps_full_validation(
        ratio, selected, tmp_path, monkeypatch):
    from auto_tune.tests.test_reference_dataset_tuning_api import (
        _redirect_log, _make_source, _make_reference, _sse_events,
    )
    from auto_tune.modules.dataset_snapshot import create_dataset_snapshot
    from auto_tune.ui import app as app_mod

    monkeypatch.chdir(tmp_path)
    _redirect_log(monkeypatch, tmp_path)
    source = _make_source(tmp_path)
    for i in range(4, 20):
        Image.new('RGB', (32, 32), color=(i, 40, 50)).save(source / f'img{i}.png')
        (source / f'img{i}.txt').write_text('0 0.5 0.5 0.2 0.2\n')
    snapshot = create_dataset_snapshot(
        source, tmp_path / 'log/dataset_snapshots', .2, 42, {0: 'defect'})
    assert (snapshot.train_count, snapshot.val_count) == (16, 4)
    detect = _make_reference(tmp_path, snapshot)
    monkeypatch.setattr(app_mod, 'find_detect_dir', lambda: str(detect))
    capture = {}

    def no_training(config, **kwargs):
        capture.update(kwargs)
        return {'iterations': [], 'error': None, 'eval_mode': 'comprehensive'}

    monkeypatch.setattr('auto_tune.modules.agent_engine.loop.run_tuning_loop', no_training)
    response = TestClient(app_mod.app).post('/tuning/start', json={
        'reference_run': 'train52', 'mode': 'dry_run', 'max_retries': 1,
        'train_ratio_percent': ratio,
    })
    assert response.status_code == 200, response.text
    assert capture['train_ratio_percent'] == ratio
    events = _sse_events(response.text)
    reference = next(e for e in events if e.get('event') == 'reference_dataset')
    assert reference['train_ratio_percent'] == ratio
    if ratio == 100:
        assert capture['train_subset_binding'] is None
        assert capture['train_data_yaml'] is None
        data_yaml = snapshot.data_yaml_path
    else:
        binding = capture['train_subset_binding']
        assert binding.ratio_percent == ratio
        assert binding.selected_count == selected
        assert binding.train_total == 16
        assert capture['train_subset_summary']['ratio_percent'] == ratio
        data_yaml = Path(capture['train_data_yaml'])
    data = yaml.safe_load(Path(data_yaml).read_text())
    base = Path(data.get('path', Path(data_yaml).parent))
    val = Path(data['val'])
    val = val if val.is_absolute() else base / val
    train = Path(data['train'])
    train = train if train.is_absolute() else base / train
    assert len(list(val.iterdir())) == 4
    assert len(list(train.iterdir())) == selected
