import copy
import unittest

from scripts.analysis.export_libero_plus_effect_grounding_records_20260924 import aggregate, margins


class GroupedExportTest(unittest.TestCase):
    def setUp(self):
        self.labels = {('libero_spatial', i): dict(original_task_id=0, category='Camera Viewpoints')
                       for i in range(2)}
        self.raw = {('libero_spatial', i): dict(evaluation_seed=42, checkpoint_fingerprint='recorded',
                    trial_ids=[0], total_episodes=1, successes=1-i,
                    success_episodes=[0] if i == 0 else [], failure_episodes=[] if i == 0 else [0],
                    _result_path=f'test{i}') for i in range(2)}

    def test_configuration_ids_collapse_into_original_task(self):
        result = aggregate(self.raw, self.labels, 42, 'recorded')
        self.assertEqual(dict(result), {('libero_spatial', 0, 'Camera Viewpoints'): [1, 2]})
        self.assertEqual(margins(result)['overall', 'overall'], [1, 2])

    def test_missing_config_rejected(self):
        with self.assertRaises(ValueError):
            aggregate(dict(list(self.raw.items())[:1]), self.labels, 42, 'recorded')

    def test_cross_seed_or_checkpoint_rejected(self):
        for field, value in [('evaluation_seed', 43), ('checkpoint_fingerprint', 'other')]:
            raw = copy.deepcopy(self.raw)
            raw['libero_spatial', 0][field] = value
            with self.assertRaises(ValueError):
                aggregate(raw, self.labels, 42, 'recorded')

    def test_duplicate_episode_rejected(self):
        self.raw['libero_spatial', 0]['success_episodes'] = [0, 0]
        with self.assertRaises(ValueError):
            aggregate(self.raw, self.labels, 42, 'recorded')


if __name__ == '__main__':
    unittest.main()
