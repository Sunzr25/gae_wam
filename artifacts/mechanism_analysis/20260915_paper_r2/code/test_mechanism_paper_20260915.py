"""CPU tests for task clustering, cross-axis interactions, and source pairing."""
import copy
import json

import numpy as np
import pytest

from scripts.analysis.prepare_mechanism_paper_20260915 import (
    BASE, PARENT, analyze, bootstrap_weights, camera_interaction, holm, load_pairs,
    summarize, unique, validate_common,
)


def rows():
    out = []
    for suite in ['A', 'B']:
        for task in range(3):
            for seed in [42, 43]:
                for config, axis in enumerate(['Camera Viewpoints', 'Other', 'Other']):
                    out.append(dict(benchmark='LIBERO-Plus', suite=suite, original_task_id=task,
                        config_id=config, evaluation_seed=seed, trial=0, perturbation=axis,
                        initial_state_fingerprint=f'{suite}/{task}/{seed}', instruction='same instruction',
                        config_name=f'config{config}', M=int((task+config+seed)%3 != 0),
                        C=int((task+2*config+seed)%4 != 0)))
    return out


def setup(rr):
    clusters = sorted({(r['suite'], r['original_task_id']) for r in rr})
    return clusters, bootstrap_weights(clusters, 2000)


def test_swap_reverses_ci_delta_interaction_not_mcnemar():
    rr = rows(); cc, ww = setup(rr)
    reverse = [dict(r, M=r['C'], C=r['M']) for r in rr]
    a, b = summarize(rr, cc, ww), summarize(reverse, cc, ww)
    assert a['delta_pp'] == -b['delta_pp']
    assert a['ci_low_pp'] == pytest.approx(-b['ci_high_pp'])
    assert a['ci_high_pp'] == pytest.approx(-b['ci_low_pp'])
    assert a['exact_mcnemar_p'] == b['exact_mcnemar_p']
    x, y = camera_interaction(rr, cc, ww), camera_interaction(reverse, cc, ww)
    assert x['interaction_pp'] == -y['interaction_pp']
    assert x['ci_low_pp'] == pytest.approx(-y['ci_high_pp'])
    assert x['bonferroni_3_low_pp'] == pytest.approx(-y['bonferroni_3_high_pp'])


@pytest.mark.parametrize('success', [0, 1])
def test_identical_no_discordance_no_division_by_zero(success):
    rr = [dict(r, M=success, C=success) for r in rows()]; cc, ww = setup(rr)
    r = summarize(rr, cc, ww)
    assert r['delta_pp'] == r['ci_low_pp'] == r['ci_high_pp'] == 0
    assert r['exact_mcnemar_p'] == 1


def test_duplicate_key_rejected():
    rr = rows()
    with pytest.raises(ValueError, match='Duplicate'):
        unique(rr + [rr[0]])


def test_missing_key_rejected():
    rr = rows()
    with pytest.raises(ValueError, match='Missing'):
        validate_common({'a': unique(rr), 'b': unique(rr[:-1])})


@pytest.mark.parametrize('field,value', [('M', 0), ('initial_state_fingerprint', 'different'),
    ('instruction', 'different'), ('perturbation', 'different'), ('config_name', 'different')])
def test_common_identity_or_outcome_mismatch_rejected(field, value):
    rr = rows(); other = copy.deepcopy(rr)
    other[0][field] = 1-rr[0][field] if field == 'M' else value
    with pytest.raises(ValueError, match='differs'):
        validate_common({'a': unique(rr), 'b': unique(other)})


def test_combined_seeds_keep_original_clusters():
    rr = rows(); cc, ww = setup(rr)
    assert len(cc) == 6 and ww.shape[1] == 6  # not 12 task x seed clusters
    for suite in ['A', 'B']:
        idx = [i for i, c in enumerate(cc) if c[0] == suite]
        np.testing.assert_array_equal(ww[:, idx].sum(1), 3)


def test_scope_counts_sum_to_overall():
    rr = rows(); cc, ww = setup(rr)
    scopes = [[r for r in rr if r['perturbation'] == a] for a in ['Camera Viewpoints', 'Other']]
    stats = [summarize(r, cc, ww) for r in scopes]; all_ = summarize(rr, cc, ww)
    for k in ['N', 'M_success', 'C_success', 'n11', 'n10', 'n01', 'n00']:
        assert sum(s[k] for s in stats) == all_[k]


def test_shared_draws_cancel_perfectly_correlated_axis_effects():
    rr = []
    for task in range(4):
        for axis in ['Camera Viewpoints', 'Other']:
            rr.append(dict(suite='A', original_task_id=task, perturbation=axis,
                           M=int(task < 2), C=int(task >= 2)))
    cc, ww = setup(rr); result = camera_interaction(rr, cc, ww)
    assert result['interaction_pp'] == result['ci_low_pp'] == result['ci_high_pp'] == 0


def test_pooled_micro_not_task_macro():
    rr = [dict(suite='A', original_task_id=0, M=1, C=0)]
    rr += [dict(suite='A', original_task_id=1, M=0, C=1) for _ in range(9)]
    cc, ww = setup(rr)
    assert summarize(rr, cc, ww)['delta_pp'] == -80  # macro would be zero


def test_deterministic_draws():
    cc, ww = setup(rows())
    np.testing.assert_array_equal(ww, bootstrap_weights(cc, 2000))


def test_holm():
    assert holm([.01, .02, .2]) == pytest.approx([.03, .04, .2])


def test_empty_comparison_rejected():
    cc, ww = setup(rows())
    with pytest.raises(ValueError, match='Empty'):
        summarize([], cc, ww)


def test_real_inputs_and_63_archived_statistics_regress_exactly():
    groups, _ = load_pairs()
    new, _, contributions = analyze(groups, 20000)
    old = json.loads((PARENT / 'paired_statistics.json').read_text())
    checks = []
    for r in old:
        c = r['comparison'].split(' - ')[1]
        if r['axis'].startswith('libero_'):
            continue
        x = next(s for s in new if s['benchmark'] == r['benchmark'] and s['control'] == c
                 and s['scope'] == r['axis'] and s['evaluation_seeds'] == r['evaluation_seeds'])
        checks.append((x, r))
    old = json.loads((BASE / 'grounding_only_seed43_complete_20260911/combined42_43_statistics.json').read_text())
    for r in old:
        if r['scope'] not in ['overall', 'axis']:
            continue
        b = {'standard': 'LIBERO', 'plus': 'LIBERO-Plus'}[r['benchmark']]
        x = next(s for s in new if s['benchmark'] == b and s['control'] == 'Grounding-only'
                 and s['scope'] == r['group'] and s['evaluation_seeds'] == '42+43')
        checks.append((x, r))
    assert len(checks) == 63
    for x, r in checks:
        for k in ['N', 'n11', 'n10', 'n01', 'n00', 'M_success', 'C_success', 'delta_pp', 'ci_low_pp', 'ci_high_pp']:
            assert x[k] == r[k], (k, x, r)
    for stat in new:
        if stat['evaluation_seeds'] != '42+43':
            continue
        subset = [r for r in contributions if r['benchmark'] == stat['benchmark']
                  and r['control'] == stat['control'] and r['scope'] == stat['scope']]
        for k in ['N', 'M_success', 'C_success', 'n10', 'n01']:
            assert sum(r[k] for r in subset) == stat[k]
