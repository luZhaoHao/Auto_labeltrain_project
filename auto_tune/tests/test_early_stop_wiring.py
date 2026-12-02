"""Real CSV/args facts stay consistent across reports, issues and decision input."""
import io
import json
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from auto_tune.modules.train_analyzer.results_parser import load_training_run
from auto_tune.modules.train_analyzer.curve_analysis import detect_early_stopping
from auto_tune.modules.train_analyzer.issue_detector import detect_issues
from auto_tune.modules.train_analyzer.analyzer import analyze_training_results


def _run(root, planned=10, actual=10, improving=True):
    run = root / 'detect/train7'
    run.mkdir(parents=True)
    args = {'model': 'yolov8n.pt', 'patience': 15, 'imgsz': 640, 'batch': 4}
    if planned is not None:
        args['epochs'] = planned
    (run / 'args.yaml').write_text(yaml.safe_dump(args))
    columns = ['epoch', 'train/box_loss', 'train/cls_loss', 'train/dfl_loss',
               'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)',
               'metrics/mAP50-95(B)', 'val/box_loss', 'val/cls_loss', 'val/dfl_loss']
    rows = [','.join(columns)]
    for i in range(actual):
        score = .35 + i * .03 if improving else .7
        rows.append(','.join(map(str, [i + 1, 2-i*.05, 2-i*.05, 2-i*.05,
                                     .8, .75, score, score*.6,
                                     2.1-i*.04, 2.1-i*.04, 2.1-i*.04])))
    (run / 'results.csv').write_text('\n'.join(rows) + '\n')
    return run


@pytest.mark.parametrize('planned,improving,expected', [
    (10, True, False), (100, True, True), (100, False, False),
])
def test_standard_report_issues_and_fact_package_agree(
        tmp_path, planned, improving, expected):
    from auto_tune.modules.agent_engine.perception import build_perception
    from auto_tune.modules.agent_engine.decision_facts import build_tuning_fact_package

    run = _run(tmp_path, planned=planned, improving=improving)
    parsed = load_training_run(str(run))
    report = analyze_training_results(str(run.parent), {}, run_name='train7',
                                      enable_llm=False, enable_vision=False)
    early = report['runs']['train7']['curve_analysis']['early_stopping']
    assert early['actual_epochs'] == 10
    assert early['planned_epochs'] == planned
    assert early['stopped_early'] is (planned > 10)
    direct_issues = detect_issues(parsed, {})
    assert ('early_stop_too_soon' in {x['type'] for x in direct_issues}) is expected
    assert ('early_stop_too_soon' in {x['type'] for x in report['runs']['train7']['issues']}) is expected
    dataset = {'module': 'dataset_analyzer', 'total_images': 20,
               'total_annotations': 20, 'summary': {}, 'class_balance': {},
               'bbox_analysis': {}}
    log = tmp_path/'log'
    log.mkdir()
    (log/'dataset_report_test.json').write_text(json.dumps(dataset))
    (log/'train7_report.json').write_text(json.dumps(report))
    perception = build_perception(log_dir=str(log), reference_run='train7')
    package = build_tuning_fact_package(
        perception, 'train7', parsed['args'], {},
        {'type': 'results_csv', 'path': str(run/'results.csv'), 'error': None})
    facts = {x['fact_id']: x['value'] for x in package['facts']}
    assert facts.get('training.issue.early_stop_too_soon', False) is expected


@pytest.mark.parametrize('planned,actual', [
    (None, 10), (0, 10), (True, 10), ('10', 10), (10, 0),
])
def test_unknown_training_budget_or_empty_csv_is_not_a_certain_early_stop(
        tmp_path, planned, actual):
    run = _run(tmp_path, planned=planned, actual=actual)
    parsed = load_training_run(str(run))
    early = detect_early_stopping(dict(parsed['results'], args=parsed['args']), {})
    assert early['stopped_early'] is None
    assert early['recommended_epochs'] is None
    assert 'early_stop_too_soon' not in {x['type'] for x in detect_issues(parsed, {})}


@pytest.mark.parametrize('entry', ['folder', 'zip', 'history'])
@pytest.mark.parametrize('planned', [10, 100])
def test_http_analysis_passes_true_epoch_facts_to_llm(
        tmp_path, monkeypatch, entry, planned):
    from auto_tune.ui import app as app_mod

    run = _run(tmp_path, planned=planned)
    monkeypatch.chdir(tmp_path)
    (tmp_path/'log').mkdir()
    monkeypatch.setattr(app_mod, 'resolve_input_allowed_roots', lambda: (tmp_path,))
    monkeypatch.setattr(app_mod, 'APP_CONFIG', {
        'project': {}, 'train_analyzer': {}, 'input_safety': {},
        'llm': {'enabled': True}, 'vision': {'enabled': False}})
    captured = []

    def fake_llm(report, config):
        captured.append(report)
        return {'train7': {'llm_diagnosis': 'test diagnosis', 'error': None}}

    monkeypatch.setattr('auto_tune.modules.train_analyzer.llm_analyzer.analyze_with_llm', fake_llm)
    monkeypatch.setattr(app_mod, 'generate_suggestion', lambda *a, **k: {
        'diagnosis': 'test', 'action': 'keep_params',
        'hyperparameter_changes': {}, 'training_overrides': {}, 'error': None})
    app_mod._invalidate_cache('load_data')
    client = TestClient(app_mod.app)
    if entry == 'folder':
        response = client.post('/api/training/analyze-folder', json={'path': str(run)})
    elif entry == 'zip':
        # The public legacy upload route stays disabled. Exercise its retained
        # parser helper directly rather than accidentally reopening the route.
        import asyncio
        from starlette.datastructures import UploadFile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            for name in ['args.yaml', 'results.csv']:
                archive.write(run/name, name)
        buffer.seek(0)
        response = asyncio.run(app_mod._analyze_train_zip(
            UploadFile(file=buffer, filename='train7.zip')))
    else:
        response = client.get('/api/training/report-by-name', params={'name': 'train7'})
    assert response.status_code == 200, getattr(response, 'text', response.body if hasattr(response, 'body') else '')
    assert captured, 'No mocked LLM call was reached'
    early = captured[0]['runs']['train7']['curve_analysis']['early_stopping']
    assert early['actual_epochs'] == 10
    assert early['planned_epochs'] == planned
    assert early['stopped_early'] is (planned > 10)
    saved_reports = list(Path('log').glob('*_report.json'))
    if entry == 'history':
        # On-demand history analysis is read-only; it returns, not publishes.
        assert not saved_reports
        saved = response.json()
    else:
        assert saved_reports
        saved = json.loads(saved_reports[0].read_text(encoding='utf-8'))
    assert saved['runs']['train7']['curve_analysis']['early_stopping'] == early
    if entry == 'folder':
        projection = json.loads(Path('log/latest_training_analysis.json').read_text(encoding='utf-8'))
        assert projection['run_name'] == 'train7'
        assert projection['metrics_status'] == 'ok'
