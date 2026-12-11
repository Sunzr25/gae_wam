import copy
from pathlib import Path

import pytest

from scripts.analysis.prepare_robotwin_seed43_eval_20260916 import reseed_overrides, validate_seed_diff


def test_exact_seed_override_and_no_checkpoint_change():
    old=['seed=42','ckpt=/run/train-seed42/step_030000.pt','EVALUATION.replan_steps=16']
    assert reseed_overrides(old)==['seed=43',*old[1:]]
    assert old[0]=='seed=42'


@pytest.mark.parametrize('old',[[],['seed=43'],['seed=42','seed=42']])
def test_ambiguous_seed_rejected(old):
    with pytest.raises(ValueError):reseed_overrides(old)


def test_only_seed_changes_allowed():
    old=dict(seed=42,EVALUATION=dict(target3d_runtime=dict(perturbation_seed=42),replan_steps=16))
    new=copy.deepcopy(old);new['seed']=43;new['EVALUATION']['target3d_runtime']['perturbation_seed']=43
    assert len(validate_seed_diff(old,new))==2
    new['EVALUATION']['replan_steps']=8
    with pytest.raises(ValueError):validate_seed_diff(old,new)


def test_runtime_and_eval_loop_identical_to_original():
    repo=Path(__file__).resolve().parents[1]
    old=(repo/'scripts/flux2/run_eval_robotwin_imagewam_full50_clean5000_random5000_8gpu_20260910.sh').read_text()
    new=(repo/'scripts/flux2/run_eval_robotwin_seed43_common_8gpu_20260916.sh').read_text()
    start='DRIVER="$(nvidia-smi'
    assert old[old.index(start):].rsplit('\necho ',1)[0]==new[new.index(start):].rsplit('\necho ',1)[0]
    assert new.index('if [[ "$MODE" == preflight ]]') < new.index('torch.cuda.device_count()')
