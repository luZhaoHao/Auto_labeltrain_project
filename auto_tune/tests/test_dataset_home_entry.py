"""The mounted-home picker works by clicking, even with an old input path."""
from auto_tune.tests.test_dataset_quick_entry_ui import (
    _render_dataset_page, _run_dataset_page,
)


def _page(tmp_path, monkeypatch, with_home=True):
    from auto_tune.ui import app as app_mod
    monkeypatch.setattr(app_mod, 'CONTAINER_HOME_ROOT',
                        str(tmp_path / ('home' if with_home else 'not-mounted')))
    return _render_dataset_page(tmp_path, monkeypatch)


def test_home_is_start_despite_existing_path_and_cancel_preserves_input(tmp_path, monkeypatch):
    facts = _run_dataset_page(_page(tmp_path, monkeypatch), 'dataset_home_contract')
    assert facts['firstPath'] == str(tmp_path/'home')
    assert facts['afterCancel'] == facts['old']


def test_visible_home_navigation_and_selection_fill_input(tmp_path, monkeypatch):
    facts = _run_dataset_page(_page(tmp_path, monkeypatch), 'dataset_home_contract')
    assert facts['homeVisible'] is True
    assert facts['homeRequest'] == str(tmp_path/'home')
    assert facts['afterSelect'] == str(tmp_path/'home') + '/ds_home'
    assert facts['explicitRoot'] == str(tmp_path/'datasets')
    assert facts['afterRootCancel'] == facts['afterSelect']
    assert facts['trainingRequest'] == '/old/training/result'
    assert facts['homeVisibleInTraining'] is False


def test_late_folder_response_does_not_overwrite_return_to_home(tmp_path, monkeypatch):
    facts = _run_dataset_page(_page(tmp_path, monkeypatch), 'dataset_home_stale_response')
    assert facts['homeAvailable'] is True
    assert facts['selected'] == facts['home']
    assert facts['displayed'] == facts['home']


def test_without_declared_home_existing_path_remains_usable(tmp_path, monkeypatch):
    facts = _run_dataset_page(_page(tmp_path, monkeypatch, False), 'dataset_home_fallback')
    assert facts['requested'] == facts['old']
    assert facts['homeVisible'] is False
