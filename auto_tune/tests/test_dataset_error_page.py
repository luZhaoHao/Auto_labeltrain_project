from pathlib import Path
from jinja2 import Environment, FileSystemLoader

def test_failed_dataset_report_renders_error_instead_of_summary_crash():
    from auto_tune.ui.app import _jinja_env
    template=_jinja_env.get_template('single_page.html')
    html=template.render(_=lambda s:s,current_lang='zh',active_page='dataset',dataset={'error':'No images found'},project={},training=None,tuning_history=[],experiment_history=[],dataset_index=[],training_config={},dataset_analyzer_config={},ai_config={})
    assert 'No images found' in html
    assert 'datasetAnalysisError' in html
