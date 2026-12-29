import json
from pathlib import Path

import numpy as np
import pytest
from tag_research.class_ap import average_precision, summarize_class_ap

def test_noninterpolated_reference_example():
    # Standard mathematical metric fixture; not model evaluation data.
    assert average_precision([0, 0, 1, 1], [.1, .4, .35, .8]) == pytest.approx(5 / 6)

def test_tied_thresholds_do_not_depend_on_input_order():
    assert average_precision([1, 0], [.5, .5]) == .5
    assert average_precision([0, 1], [.5, .5]) == .5

def test_missing_positive_class_is_explicitly_undefined():
    assert average_precision([0, 0], [.1, .2]) is None

def test_perfect_ranking():
    assert average_precision([0, 1, 1], [.1, .9, .8]) == 1


@pytest.fixture(scope='module')
def recorded():
    path = Path(__file__).resolve().parents[1] / 'reports' / 'validation-512.json'
    run = json.loads(path.read_text(encoding='utf-8'))
    rows = [r for r in run['images'] if r['split'] == 'evaluation']
    return dict(run, images=rows[:32])


@pytest.mark.parametrize('alpha,field', [(0., 'ram_scores'), (1., 'clip_cosines')])
def test_fusion_ap_uses_recorded_weight(recorded, alpha, field):
    run = dict(recorded, parameters={'alpha': alpha})
    scores = np.asarray([r[field] for r in run['images']])
    normalized = (scores - scores.mean(axis=1, keepdims=True)) / scores.std(axis=1, keepdims=True)
    classes = summarize_class_ap(run)['methods']['fusion']['per_class']
    for i, name in enumerate(run['candidates']):
        truth = [name in row['truth'] for row in run['images']]
        expected = average_precision(truth, normalized[:, i])
        assert classes[name]['ap'] == expected


def test_rejects_duplicate_candidates(recorded):
    names = recorded['candidates'].copy()
    names[-1] = names[0]
    with pytest.raises(ValueError, match='unique'):
        summarize_class_ap(dict(recorded, candidates=names))


def test_rejects_extra_score_columns(recorded):
    with pytest.raises(ValueError, match='alignment'):
        summarize_class_ap(dict(recorded, candidates=recorded['candidates'][:-1]))
