import importlib.util
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def preparation():
    sys.path.insert(0, str(REPO / 'scripts/analysis'))
    try:
        spec = importlib.util.spec_from_file_location('formal_clean',
            REPO / 'scripts/analysis/prepare_robotwin_v3_clean_30k_20260908.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.pop(0)


def test_exact_probe_to_formal_diff(preparation):
    parent = OmegaConf.load(preparation.CONFIG_DIR / 'probe_parent.yaml')
    stage = Path(parent.data.train.dataset_dirs[0]).parent
    child = preparation.make_config('imagewam', stage, Path(parent.output_dir))
    rows = preparation.differences(OmegaConf.to_container(parent), OmegaConf.to_container(child))
    assert {r['key'] for r in rows} == {
        'stop_after_steps', 'max_wall_time_seconds', 'save_every',
        'save_training_state', 'keep_latest_state_only', 'wandb.name'}
    assert child.model == parent.model and child.data == parent.data
    assert child.max_steps == 30000 and child.stop_after_steps is None
    assert child.max_wall_time_seconds is None
    assert child.save_every == 5000 and child.save_training_state
    assert not child.keep_latest_state_only and child.eval_every == 0
    assert child.batch_size * child.gradient_accumulation_steps * 8 == 384
    assert child.model.qwen_context_len == 128 and child.seed == 42
    assert child.resume is None and child.target_component_resume is None


def test_geoeffect_is_full_teacher_method(preparation):
    image = preparation.make_config('imagewam', Path('/tmp/stage'), Path('/tmp/run'))
    geo = preparation.make_config('geoeffect', Path('/tmp/stage'), Path('/tmp/run'))
    expected = OmegaConf.load(REPO / 'configs/standalone/robotwin_fastwam_20260907/geoeffect_v1.yaml')
    assert geo.model.geometric_effect == expected.geometric_effect
    assert not geo.model.mask_enabled
    assert geo.model.geometric_effect.teacher.enable_3d
    assert geo.model.geometric_effect.alignment.agreement_weight == .5
    assert geo.model.geometric_effect.loss_weight == .02
    for phase in ('train', 'val'):
        d = geo.data[phase]
        assert d.processor.mask_required and d.processor.geometry_required
        assert 'full50_clean' in d.processor.mask_sidecar_dir
        assert d.processor._target_ == image.data[phase].processor._target_
        assert d.episode_index_filter == image.data[phase].episode_index_filter
        assert d.nonidle_filter_path is None
    rows = preparation.differences(OmegaConf.to_container(image), OmegaConf.to_container(geo))
    assert all(r['key'] in {'model.geometric_effect', 'geometric_effect_learning_rate', 'wandb.name'}
               or r['key'].startswith(('data.train.processor.', 'data.val.processor.')) for r in rows)


def test_native_budget_and_retention_no_diagnostic_trainer():
    import ast
    tree = ast.parse((REPO / 'src/gae_wam/trainer.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Wan22Trainer')
    estimate = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_estimate_total_train_steps')
    scope = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[estimate], type_ignores=[])), '<budget>', 'exec'), scope)
    from types import SimpleNamespace

    assert scope['_estimate_total_train_steps'](SimpleNamespace(max_steps=30000, num_epochs=5)) == 30000
    train = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    assert any(isinstance(n, ast.While) and ast.unparse(n.test) == 'self.global_step < self.run_stop_step'
               for n in ast.walk(train))
    prune = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_prune_old_state_checkpoints')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[prune], type_ignores=[])), '<retention>', 'exec'), scope)
    scope['_prune_old_state_checkpoints'](SimpleNamespace(keep_latest_state_only=False), 'step_030000')
    shell = (REPO / 'scripts/flux2/run_robotwin_v3_clean_30k_8gpu_20260908.sh').read_text()
    assert 'scripts/train.py --config-path' in shell
    assert 'probe_robotwin_realclean8' not in shell
    assert 'compgen -A variable IMAGEWAM_DEBUG_' in shell
    assert '--master_addr=127.0.0.1' in shell and '--standalone' not in shell


def test_missing_teacher_blocks_launch(preparation, tmp_path, monkeypatch):
    import prepare_robotwin_full50_pair_20260907 as legacy
    monkeypatch.setattr(legacy, 'SIDE_AUDIT', tmp_path / 'missing-audit.json')
    cfg = preparation.make_config('geoeffect', tmp_path, tmp_path / 'run')
    for key in ('mask_sidecar_dir', 'geometry_sidecar_dir'):
        cfg.data.train.processor[key] = str(tmp_path / key)
    errors = legacy.sidecar_blockers(OmegaConf.to_container(cfg))
    assert len(errors) == 3
    assert all('missing' in error for error in errors)
