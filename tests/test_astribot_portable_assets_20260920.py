"""CPU-only path relocation tests: no model weights, CUDA or robot required."""
import copy
from pathlib import Path

import pytest

from scripts.deployment.astribot_imagewam_policy import relocate_model_assets


def test_only_three_asset_paths_change_and_original_is_unchanged(tmp_path):
    src = tmp_path / 'flux2'
    (src / 'src/flux2').mkdir(parents=True)
    (src / 'src/flux2/model.py').touch()
    base, vae = tmp_path / 'base.safetensors', tmp_path / 'ae.safetensors'
    base.touch()
    vae.touch()
    spec = dict(config=dict(seed=42, model=dict(
        flux2_src_path='/old/src', flux2_model_path='/old/base', ae_model_path='/old/ae',
        qwen_context_len=512, mask_enabled=False, geometric_effect={'enabled': True})),
        run=Path('/original/run'), checkpoint=Path('/original/run/checkpoints/weights/step_030000.pt'))
    before = copy.deepcopy(spec)
    after = relocate_model_assets(spec, flux2_src=src, flux2_model=base, vae_model=vae)
    assert spec == before
    expected = copy.deepcopy(spec)
    expected['config']['model'].update(flux2_src_path=str(src), flux2_model_path=str(base), ae_model_path=str(vae))
    assert after == expected
    assert relocate_model_assets(spec) == spec


@pytest.mark.parametrize('key', ['flux2_src', 'flux2_model', 'vae_model'])
def test_missing_local_asset_fails_without_network_fallback(tmp_path, key):
    with pytest.raises(FileNotFoundError):
        relocate_model_assets({'config': {'model': {}}}, **{key: tmp_path / 'absent'})
