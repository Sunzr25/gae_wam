import pytest

from scripts.analysis.report_libero_plus_seed44_threeway_20260907 import (
    norm_minmax, scopes, success_metrics,
)


def rows():
    return [dict(suite=f's{i%2}', original_task_id=i%3, perturbation=f'axis{i%7}',
        difficulty=str(i%5), success=i%2, duration_seconds=float(i+1),
        latency_measured=i+1, latency_mean_ms=100.+i) for i in range(70)]


def test_every_partition_retains_all_positive_and_negative_rows():
    data=rows(); groups=list(scopes(data))
    for scope in ['overall','axis','suite','difficulty']:
        subsets=[s for k,g,s in groups if k==scope]
        assert sum(len(s) for s in subsets)==len(data)
        assert sum(sum(r['success'] for r in s) for s in subsets)==35


def test_latency_is_count_weighted_not_average_of_task_means():
    data=rows(); m=success_metrics(data)
    expected=sum(r['latency_measured']*r['latency_mean_ms'] for r in data)/sum(r['latency_measured'] for r in data)
    assert m['replan_weighted_mean_ms']==pytest.approx(expected)
    assert m['success_rate_pct']==50
    assert m['successes']+m['failures']==m['N']==70


def test_norm_compares_used_minmax_not_unused_moments():
    a={'action':{'default':{'global_min':[0], 'global_max':[1], 'global_mean':[.4]}}}
    b={'action':{'default':{'global_min':[0], 'global_max':[1], 'global_mean':[.40000001]}}}
    assert norm_minmax(a)==norm_minmax(b)
    b['action']['default']['global_max']=[2]
    assert norm_minmax(a)!=norm_minmax(b)
