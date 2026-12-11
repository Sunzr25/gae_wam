"""34D S1 action-only adapter."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

PROFILES = {
    'basketball': ['put the toy basketball in toy basket frame'],
    'fold_towel': ['fold towel'],
    'penholder': ['clean the pens on the table', 'put the brushes and pens into the good luck pen holder'],
    'pack_gift': ['Pack the gift to gift box'],
}
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
HORIZON, ACTION_DIM, FPS = 16, 34, 30
# S1 torso tool-position plane in the CHASSIS frame: n @ [x,y,z] = d.
# Derived from sdk_audit_20260906_OEy4w5/astribot_sdk/astribot_config/
# robot_config/astribot_s1/{model/astribot_torso.urdf,astribot_torso.yaml}.
# First three joint axes are parallel; joint 4 rotates about the tool offset.
# The small nonzero terms retain the URDF's rounded +/-1.5708 origins.
# CPU regression derives these independently and checks FK + recorded GT.
TORSO_PLANE_NORMAL = np.array([-3.6732051032495328e-06, 0.9999999999932536,
                               1.349240164039145e-11], dtype=np.float64)
TORSO_PLANE_OFFSET = -1.2663345315228267e-06


def clamp_gripper_commands(absolute):
    """Bound absolute gripper commands only; preserve observations and raw arrays."""
    value = np.array(absolute, dtype=np.float64, copy=True)
    if value.ndim < 1 or value.shape[-1] != ACTION_DIM or not np.isfinite(value).all():
        raise ValueError('Invalid decoded actions')
    value[..., [18, 28]] = np.clip(value[..., [18, 28]], 0., 100.)
    return value


def project_torso_lateral(absolute):
    """Correct only absolute torso y (index 1); keep x/z and all rotations."""
    value = np.array(absolute, dtype=np.float64, copy=True)
    if value.ndim < 1 or value.shape[-1] != ACTION_DIM or not np.isfinite(value).all():
        raise ValueError('Invalid decoded actions')
    nx, ny, nz = TORSO_PLANE_NORMAL
    value[..., 1] = (TORSO_PLANE_OFFSET - nx*value[..., 0] - nz*value[..., 2]) / ny
    return value


def read_observation_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(state=data['state'].copy(), prompt=str(data['prompt'].item()),
                    images={key: data[key].copy() for key in CAMERAS}, obs_timestamp=1.)


def read_run(run_dir, profile, checkpoint=None):
    """Read a specific run, never latest/best or a different task's stats."""
    run = Path(run_dir).resolve()
    config = yaml.safe_load((run / 'config.yaml').read_text())
    summary = json.loads((run / 'assets/preparation_summary.json').read_text())
    if set(summary['prompts']) != set(PROFILES[profile]):
        raise ValueError('Selected run does not match the requested task/instructions')
    if any(summary[k] != v for k, v in [('action_dim', 34), ('horizon', 16), ('action_fps', 30), ('video_size', [288, 320])]):
        raise ValueError('Wrong training data contract')
    model = config['model']
    if model['proprio_dim'] != 34 or model['action_dit_config']['action_dim'] != 34 or model['qwen_context_len'] != 512 or model.get('mask_enabled'):
        raise ValueError('Require the actual 34D, Qwen512, mask-disabled model')
    if model['_target_'] != 'gae_wam.runtime.create_imagewam_flux2_klein':
        raise ValueError('Unexpected model implementation')
    effect = model.get('geometric_effect', {})
    if effect.get('enabled') and not (effect.get('teacher', {}).get('enable_3d') and effect.get('alignment', {}).get('agreement_weight') == .5):
        raise ValueError('Expected ImageWAM or full 2D+3D, not another ablation')
    weight = Path(checkpoint).resolve() if checkpoint else run / 'checkpoints/weights/step_030000.pt'
    if weight.parent != run / 'checkpoints/weights':
        raise ValueError('Checkpoint must belong to the selected run')
    return dict(run=run, config=config, profile=profile, checkpoint=weight,
                stats=run / 'assets/dataset_stats.json', qwen=run / 'assets/qwen512',
                method='2D+3D' if effect.get('enabled') else 'ImageWAM')


def deployment_config(config):
    model = copy.deepcopy(config['model'])

    model.pop('geometric_effect', None)
    model['load_text_encoder'] = False


    model.pop('skip_dit_load_from_pretrain', None)
    model['action_dit_pretrained_path'] = None
    return model


def relocate_model_assets(spec, *, flux2_src=None, flux2_model=None, vae_model=None):
    """Override machine-local asset paths in memory; never rewrite training config."""
    relocated = dict(spec, config=copy.deepcopy(spec['config']))
    for key, path in [('flux2_src_path', flux2_src),
                      ('flux2_model_path', flux2_model), ('ae_model_path', vae_model)]:
        if path is not None:
            path = Path(path).expanduser().resolve()
            if key == 'flux2_src_path':
                if not (path / 'src/flux2/model.py').is_file():
                    raise FileNotFoundError(f'Missing FLUX.2 source: {path}')
            elif not path.is_file():
                raise FileNotFoundError(path)
            relocated['config']['model'][key] = str(path)
    return relocated


def load_contexts(qwen_dir, profile):
    from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset, DEFAULT_PROMPT
    if not Path(qwen_dir).is_dir():
        raise FileNotFoundError(qwen_dir)
    owner = SimpleNamespace(qwen_text_cache_dir=str(qwen_dir), qwen_context_len=512,
                            qwen_text_cache_format='qwen3_flux2')
    contexts = {}
    for instruction in PROFILES[profile]:
        context, mask = RobotVideoDataset._get_cached_qwen_context(owner, DEFAULT_PROMPT.format(task=instruction))
        if context.shape != (512, 7680) or mask.shape != (512,) or not torch.isfinite(context).all() or not mask.any():
            raise ValueError('Invalid or incompatible Qwen512 cache')
        contexts[instruction] = (context, mask)
    return contexts


def preflight(spec):
    """CPU metadata/codec checks only; no full model allocation."""
    from gae_wam.datasets.astribot_basketball import BasketballProcessor
    from torch._subclasses.fake_tensor import FakeTensorMode
    BasketballProcessor(spec['stats'])
    contexts = load_contexts(spec['qwen'], spec['profile'])
    blockers, checkpoint = [], spec['checkpoint']
    step = None
    if not checkpoint.is_file():
        blockers.append('Missing selected checkpoint: ' + str(checkpoint))
    else:
        with FakeTensorMode():
            payload = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
        step = int(payload['step'])
        if checkpoint.name != f'step_{step:06d}.pt':
            raise ValueError('Filename/recorded step mismatch')
        if payload['mot']['mixtures.action.action_encoder.weight'].shape[-1] != 34 or payload['proprio_encoder']['weight'].shape[-1] != 34:
            raise ValueError('Checkpoint is not a 34D policy')
        if (payload.get('geometric_effect_config') or {}) != (spec['config']['model'].get('geometric_effect') or {}):
            raise ValueError('Checkpoint method does not match run config')
    for key in ('flux2_model_path', 'ae_model_path'):
        with Path(spec['config']['model'][key]).open('rb') as f:
            f.read(1)
    return dict(ready=not blockers, blockers=blockers, profile=spec['profile'], method=spec['method'],
                checkpoint=str(checkpoint), step=step, state_dim=34, action_shape=[16, 34],
                action_fps=30, video_size=[288, 320], qwen_context=512,
                prompts=list(contexts), mask_or_teacher_at_runtime=False,
                output_postprocessing=dict(gripper_indices=[18, 28], gripper_bounds=[0., 100.],
                    torso_lateral_projection=dict(frame='chassis', index=1,
                        normal=TORSO_PLANE_NORMAL.tolist(), offset=TORSO_PLANE_OFFSET)),
                gpu_model_tested=False, robot_connected=False)


def observation(obs, allowed_prompts):
    state = np.asarray(obs['state'], dtype=np.float64)
    if state.shape != (34,) or not np.isfinite(state).all():
        raise ValueError('Require one finite observed state with shape (34,), without truncation')
    prompt = obs['prompt']
    if prompt not in allowed_prompts:
        raise ValueError('Instruction is not one of this single-task checkpoint\'s cached prompts')
    timestamp = float(obs['obs_timestamp'])
    if not np.isfinite(timestamp) or timestamp <= 0:
        raise ValueError('Invalid robot observation timestamp')
    images = []
    for name in CAMERAS:
        rgb = np.asarray(obs['images'][name])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) <= 0:
            raise ValueError(f'{name}: expected HWC uint8 RGB; disable client resizing and CHW float conversion')
        images.append(rgb)
    return state.copy(), prompt, timestamp, images


class AstribotImageWAMPolicy:
    def __init__(self, model, processor, contexts, device='cuda', seed=42):
        self.model, self.processor, self.contexts = model, processor, contexts
        self.device, self.seed, self.counter = str(device), seed, 0
        self.model.eval()

    def reset(self):
        self.counter = 0

    @torch.inference_mode()
    def infer(self, obs):
        from gae_wam.datasets.astribot_basketball import compose_rgb
        state, prompt, timestamp, images = observation(obs, self.contexts)
        rgb = compose_rgb(*images)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().mul(2 / 255).sub(1).unsqueeze(0)
        normalized_state = self.processor.normalize(None, state[None])['state'][0]
        context, mask = self.contexts[prompt]


        kwargs = dict(prompt=None, input_image=image.to(self.device), action_horizon=16,
                      proprio=normalized_state.to(self.device), context=context.to(self.device),
                      context_mask=mask.to(self.device), num_inference_steps=10,
                      seed=self.seed + self.counter, rand_device='cpu')
        if self.device.startswith('cuda'):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = self.model.infer_action(**kwargs)
        else:
            result = self.model.infer_action(**kwargs)
        prediction = result['action'].detach().float().cpu()
        if prediction.shape != (16, 34) or not torch.isfinite(prediction).all():
            raise ValueError('Invalid model action tensor')
        absolute = self.processor.absolute_commands(prediction, state)
        if absolute.shape != (16, 34) or not np.isfinite(absolute).all():
            raise ValueError('Invalid decoded actions')
        absolute = clamp_gripper_commands(absolute)
        absolute = project_torso_lateral(absolute)
        self.counter += 1
        return dict(actions=np.ascontiguousarray(absolute, dtype=np.float64), obs_timestamp=timestamp)


def load_policy(spec, device='cuda:0'):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from gae_wam.datasets.astribot_basketball import BasketballProcessor
    report = preflight(spec)
    if not report['ready']:
        raise ValueError(report['blockers'])
    model = instantiate(OmegaConf.create(deployment_config(spec['config'])), device=device, model_dtype=torch.bfloat16)
    model.load_checkpoint(spec['checkpoint'])
    if model.geometric_effect_enabled or model.geometric_effect_module is not None or model.target_module_enabled:
        raise ValueError('Unexpected auxiliary inference graph')
    return AstribotImageWAMPolicy(model, BasketballProcessor(spec['stats']),
                                  load_contexts(spec['qwen'], spec['profile']), device)
