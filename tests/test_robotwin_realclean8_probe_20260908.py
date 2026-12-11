import importlib.util
import json
from pathlib import Path
import sys


def test_real_clean_probe_preserves_compute_recipe_and_is_bounded():
    scripts = Path(__file__).resolve().parents[1]/'scripts/analysis'
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location('real_clean_probe', scripts/'probe_robotwin_realclean8_20260908.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg, diff = module.make_config(Path('/tmp/test-stage'), Path('/tmp/test-output'))
    finally:
        sys.path.pop(0)
    assert cfg.batch_size * cfg.gradient_accumulation_steps * 8 == 384
    assert cfg.model.qwen_context_len == 128
    assert cfg.max_steps == 30000 and cfg.stop_after_steps == 128
    assert cfg.max_wall_time_seconds == 900 and not cfg.model.mask_enabled
    assert cfg.learning_rate == 1e-4 and cfg.warmup_steps is None
    assert cfg.mixed_precision == 'bf16'
    assert cfg.model.loss.lambda_video == .5 and cfg.model.loss.lambda_action == 1
    assert cfg.data.train.video_size == [288,256] and cfg.data.train.num_frames == 17
    assert cfg.data.train.episode_index_filter.keep_first == 50
    assert cfg.data.train.episode_index_filter.period == 550
    assert cfg.data.train.lerobot_backend == 'v3'
    assert cfg.data.train.nonidle_filter_path is None
    assert cfg.data.train.qwen_context_len == 128
    assert cfg.save_every == cfg.eval_every == 0
    assert not any(row['key'].startswith('model.') for row in diff)


def test_timing_summary_excludes_warmup_not_slow_steady_steps(tmp_path):
    path = Path(__file__).resolve().parents[1]/'scripts/analysis/summarize_robotwin_realclean8_20260908.py'
    spec = importlib.util.spec_from_file_location('real_clean_summary', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path/'imagewam'
    output.mkdir()
    (output/'protocol.json').write_text('{}')
    rows = [dict(step=i, seconds=100 if i <= 10 else i-9) for i in range(1, 13)]
    (output/'optimizer_intervals.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report = module.summarize(tmp_path)
    assert report['timed_optimizer_steps'] == 2
    assert report['mean_step_seconds'] == 2.5
    assert report['max_step_seconds'] == 3
    assert report['estimated_30000_steps_hours'] == 2.5*30000/3600
    assert report['samples_per_second'] == 384/2.5
    assert report['status'] != 'PASS'
