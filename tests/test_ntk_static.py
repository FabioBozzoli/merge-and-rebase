import sys
from pathlib import Path
from html.parser import HTMLParser
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from render_ntk_static import standalone


def test_results_are_literal_html_without_javascript():
    metric=lambda value:dict(mean=value,std=0.)
    view=dict(n=4,expected=8,classes_seen=2,classes_expected=2,metrics={
        'global.linear_feature.l2':metric(.123456),
        'contribution.feature.l2':metric([.11,.22]),
        'contribution.logits.l2':metric([1.,2.])})
    data=dict(updated='2026-12-09',training=[],pairs={'vitb16/Cars':dict(state='partial',n=4,expected=8,
        groups=['stem+resblock.0','ln_post+proj'],views={'full':view,'1':view})})
    page=standalone(data)
    assert '<script' not in page.lower()
    assert '0,123456' in page and '0,11' in page and '0,22' in page
    assert 'PARZIALE' in page and '4/8' in page
    assert page.count('<td>')>20


def test_validation_failure_keeps_values_but_not_validated_label():
    view=dict(n=4,expected=4,classes_seen=2,classes_expected=2,metrics={
        'global.linear_feature.l2':dict(mean=.123456),
        'contribution.feature.l2':dict(mean=[.11])})
    data=dict(pairs={'vitl14/Cars':dict(state='validation_failed',n=4,expected=4,
        error='Accuracy mismatch <unsafe>',groups=['stem+resblock.0'],views={'full':view})})
    page=standalone(data)
    assert 'DA VERIFICARE' in page and '0,123456' in page and '0,11' in page
    assert '&lt;unsafe&gt;' in page and '<unsafe>' not in page
