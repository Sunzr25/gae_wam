"""CPU-only scope/completion/count tests; never run a policy or simulator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.analysis import prepare_robotwin_e3_6k_4shards_20260919 as tool


class ShardTests(unittest.TestCase):
    def test_partition_complete_disjoint_deterministic(self):
        limits = {f'task{i:02}': (i % 5 + 1)*400 for i in range(50)}
        a = tool.partition(limits)
        self.assertEqual(a, tool.partition(dict(reversed(list(limits.items())))))
        self.assertEqual([len(v) for v in a.values()], [13, 13, 12, 12])
        flat = [t for tasks in a.values() for t in tasks]
        self.assertEqual(len(flat), 50)
        self.assertEqual(set(flat), set(limits))

    def test_partition_rejects_partial_panel(self):
        with self.assertRaises(ValueError):
            tool.partition({'task': 400})

    def test_pending_final_does_not_load_weights(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tool, 'checkpoint_structure') as load:
            root = Path(d)
            self.assertFalse(tool.final_gate(root)['ready'])
            with self.assertRaisesRegex(RuntimeError, 'no GPU work started'):
                tool.final_gate(root, require=True)
            load.assert_not_called()

    def test_wrong_step_completion_rejected_before_weight_load(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tool, 'checkpoint_structure') as load:
            run = Path(d)
            ckpt = run/'checkpoints/weights/step_006000.pt'
            ckpt.parent.mkdir(parents=True)
            ckpt.touch()
            tool.write(run/'completion.json', dict(step=30000, scheduler_horizon=30000, final_weights=str(ckpt)))
            with self.assertRaisesRegex(ValueError, 'exact final E3 6k'):
                tool.final_gate(run, require=True)
            load.assert_not_called()

    def test_partial_saved_weights_without_completion_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            ckpt = run/'checkpoints/weights/step_006000.pt'
            ckpt.parent.mkdir(parents=True)
            ckpt.touch()
            with self.assertRaises(RuntimeError):
                tool.final_gate(run, require=True)

    def fixture(self, root):
        packet = root/'evaluation'
        result = packet/'results'
        (result/'task').mkdir(parents=True)
        tool.write(packet/'manifest.json', dict(tasks=['task'], source={'checkpoint': '/final.pt'}, result_dirs={'clean': str(result)}))
        (result/'failed_tasks.txt').touch()
        contract = dict(checkpoint='/final.pt', seed=43, eval_num_episodes=100,
            instruction_type='unseen', action_horizon=16, replan_steps=16, num_inference_steps=10,
            robotwin_camera_layout='compact_288x256', eval_seed_manifest=None, task_configs={'clean': 'demo_clean'})
        tool.write(result/'summary.json', dict(phases=['clean'], contract=contract,
            per_task=[dict(task_name='task', clean_success_rate=0.75)]))
        rows = [dict(episode_idx=i, seed=4400000+i, instruction='Place the object.', success=i < 75) for i in range(100)]
        path = result/'task/episode_end_states.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return packet, result, path, rows

    def test_summary_checks_real_rollout_counts(self):
        with tempfile.TemporaryDirectory() as d:
            packet, _, _, _ = self.fixture(Path(d))
            report = tool.collect_shard(packet, 'clean')
            self.assertEqual((report['N'], report['success']), (100, 75))

    def test_missing_duplicate_and_wrong_seed_rejected(self):
        for kind in ('missing', 'duplicate', 'seed', 'rate', 'technical_error'):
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
                    summary = tool.load(result/'summary.json')
                    if kind == 'seed':
                        summary['contract']['seed'] = 42
                    else:
                        summary['per_task'][0]['clean_success_rate'] = 0.76
                    (result/'summary.json').write_text(json.dumps(summary))
                with self.assertRaises(ValueError):
                    tool.collect_shard(packet, 'clean')

    def test_aggregate_50_tasks_5000_per_phase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            groups = tool.partition({f'task{i}': 400 for i in range(50)})
            plan = dict(tasks=[t for ts in groups.values() for t in ts],
                jobs={j: dict(packet=str(root/j)) for j in tool.JOBS})
            tool.write(root/'plan.json', plan)
            def collect(packet, phase):
                return dict(per_task=[dict(phase=phase, task=t, N=100, success=75, success_rate=0.75)
                                     for t in groups[packet.name]])
            with patch.object(tool, 'collect_shard', side_effect=collect):
                report = tool.aggregate(root)
            for phase in tool.PHASES:
                self.assertEqual(report['overall'][phase], dict(N=5000, success=3750, success_rate=0.75))

    def test_aggregate_duplicate_tasks_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tool.write(root/'plan.json', dict(tasks=list(range(50)), jobs={j: dict(packet=str(root/j)) for j in tool.JOBS}))
            with patch.object(tool, 'collect_shard', return_value={'per_task': [dict(task='same', success=1)]}):
                with self.assertRaises(ValueError):
                    tool.aggregate(root)

    def test_gate_before_gpu_and_exclusive_run_claim(self):
        script = Path(tool.__file__).parents[1]/'flux2/run_eval_robotwin_e3_6k_common_8gpu_20260919.sh'
        text = script.read_text()
        self.assertLess(text.index('"$TOOL" check-launch'), text.index('source "$REPO/scripts/flux2/robotwin_h_dev_runtime'))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'execution_claim.json'
            tool.write(f, {'started': True})
            with self.assertRaises(FileExistsError):
                tool.write(f, {'started': True})


if __name__ == '__main__':
    unittest.main()
