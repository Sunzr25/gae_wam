"""CPU checks for the fixed Mask-ImageWAM evaluation packet; no model loading."""
import copy
import json
import unittest

from scripts.analysis.eval_libero_mask_imagewam_20260915 import (
    BUNDLE, RUN, ROBOSUITE, CHECKPOINT, macro_values, replace_overrides, source_checksums,
)


class MaskEvaluationPacketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((BUNDLE/'plan.json').read_text())

    def test_all_seeds_both_benchmarks_fixed_checkpoint(self):
        specs = self.plan['specs']
        self.assertEqual([(s['evaluation_seed'], s['benchmark']) for s in specs],
                         [(seed, b) for seed in [42, 43, 44] for b in ['standard', 'plus']])
        for s in specs:
            self.assertEqual(s['checkpoint'], str(CHECKPOINT))
            self.assertEqual(s['training_seed'], 42)
            self.assertEqual(s['checkpoint_step'], 34720)
            self.assertEqual(s['rollouts'], 1000 if s['benchmark'] == 'standard' else 10030)
            self.assertEqual(s['trial_start'], 0)
            self.assertEqual(s['num_gpus'], 1 if s['evaluation_seed'] == 42 else 8)

    def test_mask_no_oracle_and_action_only(self):
        for s in self.plan['specs']:
            c = s['resolved_config']
            self.assertTrue(c['model']['mask_enabled'])
            self.assertEqual(c['model']['mask_dropout_prob'], .5)
            self.assertEqual(c['model']['qwen_context_len'], 512)
            self.assertFalse(c['model'].get('geometric_effect', {}).get('enabled', False))
            self.assertEqual(c['EVALUATION']['mask_provider'], 'none')
            self.assertEqual(c['EVALUATION']['action_mode'], 'baseline')
            self.assertEqual(c['EVALUATION']['action_horizon'], 16)
            self.assertEqual(c['EVALUATION']['replan_steps'], 12)
            self.assertEqual(c['eval_num_inference_steps'], 10)


            self.assertEqual(c['seed'], s['evaluation_seed'])

    def test_only_logging_macro_diff(self):
        from pathlib import Path
        expected = macro_values(ROBOSUITE/'macros.py')
        expected['FILE_LOGGING_LEVEL'] = None
        self.assertEqual(macro_values(Path(self.plan['code'])/'vendor/robosuite/macros.py'), expected)

    def test_model_source_identical_to_training_snapshot(self):
        from pathlib import Path
        code = Path(self.plan['code'])
        for p in (code/'src').rglob('*.py'):
            self.assertEqual(p.read_bytes(), (RUN/'code'/p.relative_to(code)).read_bytes(), str(p))
        self.assertEqual(source_checksums(code), self.plan['source_checksums'])

    def test_overrides_replace_without_duplicate_keys(self):
        original = ['a=1', '++model.mask_enabled=false']
        saved = copy.deepcopy(original)
        out = replace_overrides(original, {'a=': '2', '++model.mask_enabled=': 'true', 'b=': '3'})
        self.assertEqual(out, ['a=2', '++model.mask_enabled=true', 'b=3'])
        self.assertEqual(original, saved)


if __name__ == '__main__': unittest.main()
