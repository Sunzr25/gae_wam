import pytest

from scripts.analysis.robotwin_motion_group_projection import aggregate, forecast, motion_group, validate_rows


def row(i,e,ni=100,ne=100,group='movable_target'):
    return dict(task='example',group=group,imagewam=dict(N=ni,success=i),effectwam=dict(N=ne,success=e))


def test_categories_are_physics_based():
    assert motion_group('press_stapler')=='static_contact'
    assert motion_group('open_microwave')=='fixed_base_articulated'
    assert motion_group('shake_bottle')=='movable_target'


def test_net_is_sum_of_positive_and_negative_task_differences():
    out=aggregate([row(20,30),row(10,5),row(0,0)])
    assert (out['net_success'],out['wins'],out['ties'],out['losses'])==(5,1,1,1)
    assert out['positive_task_delta_sum']+out['negative_task_delta_sum']==out['net_success']


def test_finished_pairs_never_get_projected_over():
    out=forecast([row(10,20)],dict(movable_target=-99),bounded=True)
    assert out['net_success']==10


def test_relative_success_ratio_sensitivity():
    out=forecast([row(10,20),row(40,0,ne=0)],dict(movable_target=1.1),relative=True)
    assert out['net_success']==pytest.approx(14.)


def test_projection_respects_observed_successes_and_remaining_budget():
    out=forecast([row(7,4,ne=52),row(15,7,ne=91)],dict(movable_target=-5),bounded=True)
    assert out['per_task'][0]['projected_effect_success']==4
    out=forecast([row(15,7,ne=91)],dict(movable_target=20),bounded=True)
    assert out['per_task'][0]['projected_effect_success']==16


@pytest.mark.parametrize('rows',[
    [dict(episode_idx=0,seed=1,success=True),dict(episode_idx=0,seed=2,success=False)],
    [dict(episode_idx=1,seed=1,success=True)],
    [dict(episode_idx=0,seed=1,success=None)],
])
def test_invalid_episode_records_rejected(rows):
    with pytest.raises(ValueError):validate_rows(rows,'toy')
