"""CPU-only tests: final checkpoint gate, seed/method identity, full50 counts."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from scripts.analysis import prepare_robotwin_e3_i1_full30k_seed42_4shards_20260921 as tool
from scripts.analysis.prepare_robotwin_e1_full30k_4shards_20260919 import partition as e1_partition


class ShardTests(unittest.TestCase):
    def test_partition_matches_e1_and_is_disjoint(self):
        limits = {f'task{i:02}': (i % 5 + 1)*400 for i in range(50)}
        groups = tool.partition(limits)
        self.assertEqual(groups, e1_partition(limits))
        self.assertEqual(groups, tool.partition(dict(reversed(list(limits.items())))))
        self.assertEqual([len(g) for g in groups.values()], [13, 13, 12, 12])
        self.assertEqual(len({t for g in groups.values() for t in g}), 50)

    def test_partition_rejects_small_panel(self):
        with self.assertRaises(ValueError):
            tool.partition({'task': 400})

    def test_missing_final_and_incomplete_write_block_launch(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tool, 'checkpoint_structure') as loader:
            root = Path(d)
            self.assertFalse(tool.final_gate(root)['ready'])
            with self.assertRaisesRegex(RuntimeError, 'no GPU work started'):
                tool.final_gate(root, require=True)
            path = root/'checkpoints/weights/step_030000.pt'
            path.parent.mkdir(parents=True)
            path.touch()
            with self.assertRaises(RuntimeError):
                tool.final_gate(root, require=True)
            loader.assert_not_called()

    def test_6k_completion_rejected(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tool, 'checkpoint_structure') as loader:
            root = Path(d)
            path = root/'checkpoints/weights/step_030000.pt'
            path.parent.mkdir(parents=True)
            path.touch()
            tool.write(root/'completion.json', dict(step=6000, scheduler_horizon=30000, final_weights=str(path)))
            with self.assertRaisesRegex(ValueError, 'exact final 30k'):
                tool.final_gate(root, require=True)
            loader.assert_not_called()

    def small_checkpoint(self, root, model_config, saved_config):
        path = root/'checkpoints/weights/step_030000.pt'
        path.parent.mkdir(parents=True)
        torch.save(dict(step=30000, geometric_effect_config=saved_config,
            mot={'mixtures.action.action_encoder.weight': torch.zeros(2, 14)},
            proprio_encoder={'weight': torch.zeros(2, 14)}), path)
        (root/'config.yaml').write_text(yaml.safe_dump({'model': model_config}))
        tool.write(root/'completion.json', dict(step=30000, scheduler_horizon=30000, final_weights=str(path)))

    def test_i1_empty_auxiliary_metadata_supported(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.small_checkpoint(root, {}, {})
            self.assertTrue(tool.final_gate(root, require=True)['ready'])

    def test_e3_auxiliary_metadata_must_match(self):
        cfg = dict(enabled=True, loss_weight=.01, alignment={'agreement_weight': .25})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.small_checkpoint(root, {'geometric_effect': cfg}, cfg)
            self.assertTrue(tool.final_gate(root, require=True)['ready'])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.small_checkpoint(root, {'geometric_effect': cfg}, {})
            with self.assertRaisesRegex(ValueError, 'method metadata'):
                tool.final_gate(root, require=True)

    def fixture(self, root):
        packet = root/'evaluation'
        result = packet/'results'
        (result/'task').mkdir(parents=True)
        tool.write(packet/'manifest.json', dict(tasks=['task'], source={'checkpoint': '/final.pt'}, result_dirs={'clean': str(result)}))
        (result/'failed_tasks.txt').touch()
        contract = dict(checkpoint='/final.pt', seed=42, eval_num_episodes=100,
            instruction_type='unseen', action_horizon=16, replan_steps=16, num_inference_steps=10,
            robotwin_camera_layout='compact_288x256', eval_seed_manifest=None, task_configs={'clean': 'demo_clean'})
        tool.write(result/'summary.json', dict(phases=['clean'], contract=contract,
            per_task=[dict(task_name='task', clean_success_rate=.75)]))
        rows = [dict(episode_idx=i, seed=4300000+i, instruction='Place the object.', success=i < 75) for i in range(100)]
        path = result/'task/episode_end_states.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return packet, result, path, rows

    def test_real_rollout_counts(self):
        with tempfile.TemporaryDirectory() as d:
            packet, _, _, _ = self.fixture(Path(d))
            s = tool.collect_shard(packet, 'clean')
            self.assertEqual((s['N'], s['success']), (100, 75))

    def test_missing_duplicate_wrong_seed_and_protocol_rejected(self):
        for kind in ('missing', 'duplicate', 'seed43', 'checkpoint', 'replan', 'rate', 'technical_error'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                packet, result, path, rows = self.fixture(Path(d))
                if kind == 'missing':
                    path.write_text(''.join(json.dumps(r)+'\n' for r in rows[:-1]))
                elif kind == 'duplicate':
                    rows[-1] = rows[-2]
                    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                elif kind == 'technical_error':
                    (result/'failed_tasks.txt').write_text('task\n')
                else:
                    s = tool.load(result/'summary.json')
                    if kind == 'seed43': s['contract']['seed'] = 43
                    elif kind == 'checkpoint': s['contract']['checkpoint'] = '/other.pt'
                    elif kind == 'replan': s['contract']['replan_steps'] = 8
                    else: s['per_task'][0]['clean_success_rate'] = .76
                    (result/'summary.json').write_text(json.dumps(s))
                with self.assertRaises(ValueError):
                    tool.collect_shard(packet, 'clean')

    def plan_fixture(self, root, method):
        groups = tool.partition({f'task{i}': 400 for i in range(50)})
        plan = dict(method=method, training_run=str(tool.TRAINING_RUNS[method]),
            tasks=[t for ts in groups.values() for t in ts],
            jobs={j: dict(packet=str(root/j)) for j in tool.JOBS})
        tool.write(root/'plan.json', plan)
        for job in tool.JOBS:
            (root/job).mkdir()
            tool.write(root/job/'manifest.json', dict(profile=method+'_independent_full30k',
                training_seed=42, evaluation_seed=42,
                source={'checkpoint': str(tool.TRAINING_RUNS[method]/'checkpoints/weights/step_030000.pt')}))
        return groups

    def test_aggregate_both_methods_5000_per_phase(self):
        for method in tool.TRAINING_RUNS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                groups = self.plan_fixture(root, method)
                def collect(packet, phase):
                    return dict(per_task=[dict(phase=phase, task=t, N=100, success=75, success_rate=.75)
                                         for t in groups[packet.name]])
                with patch.object(tool, 'collect_shard', side_effect=collect):
                    report = tool.aggregate(method, root)
                self.assertEqual(report['evaluation_seed'], 42)
                for phase in tool.PHASES:
                    self.assertEqual(report['overall'][phase], dict(N=5000, success=3750, success_rate=.75))

    def test_aggregate_wrong_method_or_duplicate_tasks_rejected(self):
        for kind in ('method', 'duplicate'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.plan_fixture(root, 'e3')
                with patch.object(tool, 'collect_shard', return_value={'per_task': [dict(task='same', success=1)]}):
                    with self.assertRaises(ValueError):
                        tool.aggregate('i1' if kind == 'method' else 'e3', root)

    def test_gate_precedes_gpu_and_claim_is_exclusive(self):
        folder = Path(tool.__file__).parents[1]/'flux2'
        common = folder/'run_eval_robotwin_e3_i1_30k_seed42_common_8gpu_20260921.sh'
        source = common.read_text()
        self.assertLess(source.index('"$TOOL" check-launch'), source.index('source "$REPO/scripts/flux2/robotwin_h_dev_runtime'))
        for method in tool.TRAINING_RUNS:
            for index in range(1, 5):
                script = folder/f'run_eval_robotwin_{method}_30k_seed42_shard{index}_8gpu_20260921.sh'
                subprocess.run(['bash', '-n', str(script)], check=True)
                self.assertIn(f'{method} shard{index}', script.read_text())
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'execution_claim.json'
            tool.write(f, {'started': True})
            with self.assertRaises(FileExistsError):
                tool.write(f, {'started': True})


if __name__ == '__main__':
    unittest.main()
