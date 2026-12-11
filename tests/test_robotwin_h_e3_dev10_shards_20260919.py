"""CPU tests for E3's disjoint E1-matched fixed-10 evaluation preparation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.analysis import prepare_robotwin_h_e3_dev10_4shards_20260919 as tool


class E3DevTests(unittest.TestCase):
    def fixture(self):
        tasks = [f'task{i:02}' for i in range(50)]
        limits = {t: 400+(i % 6)*100 for i,t in enumerate(tasks)}
        args = ['EVALUATION.action_horizon=16', 'EVALUATION.replan_steps=16',
            'EVALUATION.num_inference_steps=10', 'EVALUATION.skip_get_obs_within_replan=false',
            'EVALUATION.eval_num_episodes=10', 'EVALUATION.eval_seed_manifest=/fixed.json']
        m = dict(tasks=tasks, task_step_limits=limits,
            command_overrides={p: args[:] for p in tool.PHASES},
            result_dirs={p: f'/results/{p}' for p in tool.PHASES})
        return m, dict(groups=tool.partition(limits))

    def test_four_shards_exact_1000_disjoint_rollouts(self):
        m, plan = self.fixture()
        groups = [tool.selected_jobs(Path('/packet'), m, plan, s) for s in tool.JOBS]
        ids = [j['id'] for group in groups for j in group]
        self.assertEqual(len(ids), 100)
        self.assertEqual(len(set(ids)), 100)
        self.assertEqual([sum(j['episodes'] for j in g) for g in groups], [260, 260, 240, 240])
        for phase in tool.PHASES:
            self.assertEqual(sum(j['episodes'] for g in groups for j in g if j['phase'] == phase), 500)

    def test_duplicate_or_missing_tasks_rejected(self):
        for mutation in ('duplicate', 'missing'):
            with self.subTest(mutation=mutation):
                m, plan = self.fixture()
                if mutation == 'duplicate':
                    plan['groups']['shard2'][0] = plan['groups']['shard1'][0]
                else:
                    plan['groups']['shard1'].pop()
                with self.assertRaises(ValueError):
                    tool.selected_jobs(Path('/packet'), m, plan, 'shard1')

    def test_100_episode_main_table_config_rejected(self):
        m, plan = self.fixture()
        m['command_overrides']['clean'] = [a.replace('episodes=10', 'episodes=100') for a in m['command_overrides']['clean']]
        with self.assertRaises(ValueError):
            tool.selected_jobs(Path('/packet'), m, plan, 'shard1')

    def test_only_checkpoint_and_packet_paths_normalized(self):
        a = dict(seed=42, ckpt='/old.pt', output_dir='/unused', EVALUATION={'output_dir': '/old_packet/clean', 'replan_steps':16})
        b = dict(seed=42, ckpt='/new.pt', output_dir='/other_timestamp', EVALUATION={'output_dir': '/new_packet/clean', 'replan_steps':16})
        self.assertEqual(tool.normalized(a, '/old_packet', '/old.pt'), tool.normalized(b, '/new_packet', '/new.pt'))
        b['seed'] = 43
        self.assertNotEqual(tool.normalized(a, '/old_packet', '/old.pt'), tool.normalized(b, '/new_packet', '/new.pt'))

    def rows(self, shard, missing=False, all_missing=False):
        m, plan = self.fixture()
        return [dict(phase=p, task=t, episode_idx=i, scene_seed=7000000+i,
            instruction='Move the object.',
            success=None if all_missing or (missing and p=='random' and t=='task00' and i==0) else i<8,
            technical_missing=all_missing or (missing and p=='random' and t=='task00' and i==0),
            evaluation_seed=42, checkpoint='/e3/step_006000.pt')
            for p in tool.PHASES for t in plan['groups'][shard] for i in range(10)]

    def test_technical_missing_not_failure_or_full_panel_rate(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(tool, 'collect', side_effect=lambda root,s: ({}, self.rows(s, missing=True))):
                result = tool.aggregate(Path(d))
            self.assertEqual(result['clean']['full_panel_success_rate'], .8)
            self.assertEqual(result['random']['valid'], 499)
            self.assertEqual(result['random']['technical_missing'], 1)
            self.assertEqual(result['random']['success'], 399)
            self.assertIsNone(result['random']['full_panel_success_rate'])

    def test_all_missing_no_division_by_zero(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(tool, 'collect', side_effect=lambda root,s: ({}, self.rows(s, all_missing=True))):
                result = tool.aggregate(Path(d))
            for p in tool.PHASES:
                self.assertEqual(result[p]['technical_missing'], 500)
                self.assertIsNone(result[p]['valid_only_success_rate'])
                self.assertIsNone(result[p]['full_panel_success_rate'])

    def test_aggregation_rejects_duplicate_identities(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(tool, 'collect', side_effect=lambda root,s: ({}, self.rows('shard1'))):
                with self.assertRaises(ValueError):
                    tool.aggregate(Path(d))

    def test_cpu_check_before_gpu_runtime(self):
        shell = Path(tool.__file__).parents[1]/'flux2/run_eval_robotwin_h_e3_dev10_common_8gpu_20260919.sh'
        text = shell.read_text()
        self.assertLess(text.index('"$TOOL" preflight'), text.index('source "$REPO/scripts/flux2/robotwin_h_dev_runtime'))
        self.assertIn('if [[ "$MODE" == preflight ]]; then exit 0; fi', text)


if __name__ == '__main__':
    unittest.main()
