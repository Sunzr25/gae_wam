"""CPU regressions for the matched evaluator, without SAPIEN or GPU rollouts."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import yaml

from scripts.analysis.prepare_robotwin_geoeffect_full50_eval_20260911 import (
    REFERENCE, TRAIN_RUN, FINAL, SIDECAR_KEYS, deployment_source, differences,
    inspect_checkpoint, check_final, remap,
)
from scripts.analysis.prepare_robotwin_imagewam_full50_eval_20260910 import task_override, TASK_CONFIG

REPO = Path(__file__).resolve().parents[1]


def training():
    return yaml.safe_load((TRAIN_RUN / 'config.yaml').read_text())


def test_deployment_matches_actual_imagewam_and_leaves_training_untouched():
    original = training()
    before = copy.deepcopy(original)
    reference = json.loads((REFERENCE / 'manifest.json').read_text())
    source = deployment_source(original)
    generated = task_override(source, reference['packet'] + '/assets/dataset_stats.json')
    baseline = yaml.safe_load((REFERENCE / f'code/configs/task/{TASK_CONFIG}.yaml').read_text())
    assert not differences(baseline, generated)
    assert original == before
    assert 'geometric_effect' not in source['model']
    assert all(k not in source['data']['train']['processor'] for k in SIDECAR_KEYS)
    assert source['model']['mask_enabled'] is False


@pytest.mark.parametrize('error', ('2d_only', 'direct', 'grounding_only', 'wrong_seed', 'wrong_steps'))
def test_reject_wrong_training_method(error):
    source = training()
    effect = source['model']['geometric_effect']
    if error == '2d_only': effect['teacher']['enable_3d'] = False
    elif error == 'direct': effect['supervision_mode'] = 'direct_alignment'
    elif error == 'grounding_only': effect['alignment']['agreement_weight'] = 0
    elif error == 'wrong_seed': source['seed'] = 43
    else: source['max_steps'] = 25000
    with pytest.raises(ValueError): deployment_source(source)


def test_final_checkpoint_gate_does_not_use_earlier_weights(tmp_path):
    (tmp_path / 'step_025000.pt').write_bytes(b'not a substitute')
    result, blockers = check_final(tmp_path / 'step_030000.pt', {}, '/not/read')
    assert result == dict(present=False, expected_step=30000)
    assert len(blockers) == 1 and 'no earlier-step fallback' in blockers[0]
    assert FINAL.name == 'step_030000.pt'


def test_existing_geo_checkpoint_structure_only_not_selected_for_eval():

    path = TRAIN_RUN / 'checkpoints/weights/step_015000.pt'
    if not path.exists(): pytest.skip('Historical structural audit checkpoint no longer retained')
    reference = json.loads((REFERENCE / 'manifest.json').read_text())
    result = inspect_checkpoint(path, 15000, training()['model']['geometric_effect'], reference['source']['checkpoint'])
    assert result['public_weight_shapes_match'] and result['training_effect_present']
    with pytest.raises(ValueError, match='Wrong checkpoint step'):
        inspect_checkpoint(path, 30000, training()['model']['geometric_effect'], reference['source']['checkpoint'])
    assert FINAL.name == 'step_030000.pt'


def test_protocol_remapping_only_changes_paths():
    value = dict(seed=42, ckpt='/oldrun/step_030000.pt', task='adjust_bottle',
                 args=['EVALUATION.robotwin_root=/oldpacket/code/third_party/RoboTwin',
                       'EVALUATION.skip_get_obs_within_replan=false', 'EVALUATION.num_inference_steps=10'])
    out = remap(value, [('/oldpacket', '/newpacket'), ('/oldrun', '/newrun')])
    assert out['seed'] == 42 and out['task'] == 'adjust_bottle'
    assert out['args'][1:] == value['args'][1:]
    assert out['ckpt'] == '/newrun/step_030000.pt'


def toy_model(effect):
    from gae_wam.models.backbones.imagewam import ImageWAM
    video = nn.Module()
    video.transformer = nn.Module()
    video.transformer.img_in = nn.Linear(4, 4)
    video.adapt_checkpoint_state_for_mask = lambda state, **kw: state
    action = nn.Linear(14, 14)
    action.action_dim = 14
    return ImageWAM(video, action, nn.ModuleList([video, action]), nn.Identity(),
                    text_dim=8, proprio_dim=14, stack='flux2', qwen_context_len=128,
                    geometric_effect_config=effect, device='cpu', torch_dtype=torch.float32)


def test_real_checkpoint_loader_ignores_aux_heads_but_keeps_policy_weights(tmp_path):
    from experiments.target3d_runtime import model_uses_target3d
    trained = toy_model(training()['model']['geometric_effect'])
    deployed = toy_model(None)
    path = tmp_path / 'toy_geo.pt'
    trained.save_checkpoint(path, step=30000)
    deployed.load_checkpoint(path)
    for k, value in trained.mot.state_dict().items():
        assert torch.equal(value, deployed.mot.state_dict()[k])
    for k, value in trained.proprio_encoder.state_dict().items():
        assert torch.equal(value, deployed.proprio_encoder.state_dict()[k])
    assert deployed.geometric_effect_module is None
    assert not deployed.geometric_effect_enabled and not model_uses_target3d(deployed)


def test_skipping_render_updates_changes_random_light_and_rng():

    source = REFERENCE / 'code/third_party/RoboTwin/envs/_base_task.py'
    tree = ast.parse(source.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_update_render')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    update = namespace['_update_render']
    def simulate(calls):
        colors = []
        scene = SimpleNamespace(ambient_light=[.5, .5, .5], update_render=lambda: None)
        scene.set_ambient_light = lambda v: setattr(scene, 'ambient_light', v)
        camera = SimpleNamespace(get_pose=lambda: None)
        env = SimpleNamespace(crazy_random_light=True, point_light_lst=[SimpleNamespace(set_color=colors.append)],
            direction_light_lst=[], scene=scene,
            cameras=SimpleNamespace(update_wrist_camera=lambda *a: None),
            robot=SimpleNamespace(left_camera=camera, right_camera=camera))
        np.random.seed(42)
        for _ in range(calls): update(env)
        return colors[-1], np.random.get_state()[1].copy(), np.random.rand()
    old = np.random.get_state()
    try:
        full, skipped = simulate(16), simulate(1)
        assert not np.array_equal(full[0], skipped[0])
        assert full[2] != skipped[2]
    finally:
        np.random.set_state(old)


def test_launcher_keeps_original_runtime_and_eval_loop():
    old = (REPO / 'scripts/flux2/run_eval_robotwin_imagewam_full50_clean5000_random5000_8gpu_20260910.sh').read_text()
    new = (REPO / 'scripts/flux2/run_eval_robotwin_geoeffect_full50_clean5000_random5000_8gpu_20260911.sh').read_text()
    start = 'DRIVER="$(nvidia-smi'

    a = old[old.index(start):].rsplit('\necho ', 1)[0]
    b = new[new.index(start):].rsplit('\necho ', 1)[0]
    assert a == b
    assert 'MODE="${1:-preflight}"' in new
    assert new.index('prepare_robotwin_geoeffect_full50_eval_20260911.py') < new.index('torch.cuda.device_count()')
