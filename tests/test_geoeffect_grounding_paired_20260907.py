import pytest
from scripts.analysis.geoeffect_grounding_paired_20260907 import statistics, unique, paired, cluster_counts


def rows():
    return [dict(suite=f's{j//10}',original_task_id=j%10,evaluation_seed=s,M=(j+s)%3>0,C=(j+s)%4>0)
            for s in [42,43] for j in range(40)]


def test_swap_changes_delta_and_ci_sign_not_p():
    a=rows();b=[dict(r,M=r['C'],C=r['M']) for r in a]
    x,y=statistics(a),statistics(b)
    assert x['delta_pp']==-y['delta_pp']
    assert x['ci_low_pp']==pytest.approx(-y['ci_high_pp'])
    assert x['ci_high_pp']==pytest.approx(-y['ci_low_pp'])
    assert x['mcnemar_exact_p']==y['mcnemar_exact_p']


def test_identical_no_discordance():
    a=[dict(r,C=r['M']) for r in rows()];s=statistics(a)
    assert s['delta_pp']==s['ci_low_pp']==s['ci_high_pp']==0
    assert s['mcnemar_exact_p']==1


def test_duplicate_key_rejected():
    r=dict(benchmark='x',suite='s',original_task_id=0,config_id=1,evaluation_seed=42,trial=0)
    with pytest.raises(ValueError,match='duplicate'):unique([r,r])


def test_missing_key_rejected():
    with pytest.raises(ValueError,match='missing'):paired({1:{}},{})


def test_sums_and_seed_cluster_identity():
    a=rows();s=statistics(a)
    assert len(cluster_counts(a))==40
    assert s['N']==sum(s[x] for x in ['n11','n10','n01','n00'])
    assert s['M_success']==sum(r['M'] for r in a)
    assert s['C_success']==sum(r['C'] for r in a)
    assert sum(statistics([r for r in a if r['suite']==suite],samples=20)['M_success'] for suite in {r['suite'] for r in a})==s['M_success']
