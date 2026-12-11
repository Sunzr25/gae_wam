"""CPU tests only."""
import ast
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.analysis.figure3_capture_recorder import (
    ObservationRecorder, aligned_steps, dump, initial_fingerprint, no_retry_reset,
    reserve_attempt, update_attempt)
from scripts.analysis.prepare_figure3_rollout_capture import (
    config_diff, load_function, selected_candidates)

ROOT = Path(__file__).resolve().parents[1]


class FakeEnv:
    def __init__(self, done_at=5):
        self.count = 0; self.received = []; self.done_at = done_at
    def obs(self):
        arr = np.zeros((12,16,3),np.uint8); arr[:,:,0] = self.count; arr[0,0,2] = 255
        return {'agentview_image': arr, 'robot0_eye_in_hand_image': arr.copy()}
    def reset(self):
        self.count = 0
        return self.obs()
    def set_init_state(self, state):
        return self.obs()
    def step(self, action):
        self.received.append(action); self.count += 1
        return self.obs(), 0., self.count >= self.done_at, {}
    def get_sim_state(self):
        return np.array([self.count, 2.], dtype=np.float64)


class RetryEnv:
    def __init__(self, inner):
        self.env=inner
    def reset(self):
        success = False
        while not success:
            try:
                obs = self.env.reset()
                success = True
            except ValueError:
                pass
            finally:
                continue
        return obs


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = np.array([1.,2.])

    def recorder(self, env=None, name='capture', **kwargs):
        return ObservationRecorder(env or FakeEnv(), self.root/name,
                                   initial_fingerprint(self.state), wait_steps=2, **kwargs)

    def test_observation_and_actual_action_unmodified_including_terminal(self):
        env=FakeEnv(done_at=3); r=self.recorder(env)
        r.reset(); r.set_init_state(self.state)
        for _ in range(3):
            action=[0.,0.,0.,0.,0.,0.,-1.]
            output=r.step(action)
            self.assertIs(env.received[-1], action)
            np.testing.assert_array_equal(np.asarray(Image.open(r.directory/'agentview'/f'{env.count:06d}.png')),output[0]['agentview_image'])
        meta=r.finish(success=True)
        self.assertEqual(meta['frame_count_per_camera'],4)
        self.assertEqual(meta['environment_steps'],3)
        self.assertTrue(r.actions[-1]['done'])
        self.assertEqual(r.frames[-1]['sampling'],'post_env_step')

    def test_recorder_does_not_consume_rng(self):
        random.seed(2); np.random.seed(2)
        a=random.getstate(); b=np.random.get_state()
        r=self.recorder();r.reset();r.set_init_state(self.state);r.step([0]*7);r.finish(success=False)
        self.assertEqual(random.getstate(),a)
        np.testing.assert_array_equal(np.random.get_state()[1],b[1])

    def test_start_matching_and_mismatch_stop_without_retry(self):
        r=self.recorder(name='left'); r.reset(); r.set_init_state(self.state)
        r.step([0]*7);r.step([0]*7);r.finish(success=False)
        right=self.recorder(name='right',reference=r.directory);right.reset();right.set_init_state(self.state)
        right.step([0]*7);right.step([0]*7)
        self.assertEqual(len(right.pair_checks),2)
        Image.new('RGB',(16,12)).save(r.directory/'agentview/000000.png')
        wrong=self.recorder(name='wrong',reference=r.directory);wrong.reset()
        with self.assertRaisesRegex(ValueError,'Paired start mismatch'):wrong.set_init_state(self.state)
        with self.assertRaises(RuntimeError):right.reset()

    def test_fingerprint_matches_formal_evaluator_function(self):
        import hashlib
        official=load_function(ROOT/'experiments/libero/eval_libero_single.py','fingerprint_initial_state',dict(np=np,hashlib=hashlib,json=json))
        self.assertEqual(initial_fingerprint(self.state),official(self.state))

    def test_no_retry_adapter_normal_and_error(self):
        fn=no_retry_reset(RetryEnv.reset)
        e=FakeEnv(); self.assertIsInstance(fn(RetryEnv(e)),dict)
        calls=[]
        def bad():calls.append(1);raise ValueError('technical reset error')
        with self.assertRaisesRegex(ValueError,'technical reset error'):
            fn(RetryEnv(SimpleNamespace(reset=bad)))
        self.assertEqual(len(calls),1)

    def test_nonfinite_action_rejected(self):
        r=self.recorder();r.reset();r.set_init_state(self.state)
        with self.assertRaises(ValueError):r.step([np.nan]*7)
        self.assertEqual(r.env.count,0)

    def test_alignment_marks_termination(self):
        ticks, rows=aligned_steps([4,10],2,5)
        self.assertEqual(ticks,[2,4,6,8,10])
        self.assertEqual(rows[0],[2,4,None,None,None])

    def test_original_episode_function_with_recorder_cpu(self):

        class Progress:
            def __init__(self,*a,**kw):pass
            def update(self,*a):pass
            def close(self):pass
        cfg=SimpleNamespace(EVALUATION={'task_suite_name':'libero_goal','num_steps_wait':2,
            'replan_steps':2,'save_rollout_video':False,'visualize_future_video':False})
        class AttrDict(dict):
            __getattr__=dict.__getitem__
        cfg.EVALUATION=AttrDict(cfg.EVALUATION)
        rec=self.recorder(FakeEnv(done_at=5))
        def query(**kw):
            acts=np.zeros((4,7));rec.note_query(acts)
            return acts, {}, None
        namespace=dict(np=np,tqdm=Progress,_get_max_steps=lambda _:10,
                       _get_future_frame_capture_steps=lambda _:[0],
                       get_libero_dummy_action=lambda:[0,0,0,0,0,0,-1],_predict_action_chunk=query)
        function=load_function(ROOT/'experiments/libero/eval_libero_single.py','run_single_episode',namespace)
        result=function(rec,self.state,'toy',None,None,cfg,0,action_horizon=4,input_w=16,input_h=12,model_device='cpu')
        self.assertTrue(result[0]);self.assertEqual(rec.steps,5)
        self.assertEqual(len(rec.queries),2)
        self.assertEqual(rec.actions[-1]['query_offset'],0)
        self.assertEqual(len(rec.frames),12)

    def init_ledger(self):
        dump(self.root/'locked_candidates.json',dict(candidates=[dict(case_id=f'C{i}') for i in range(6)]))
        dump(self.root/'budget_ledger.json',dict(hard_episode_limit=12,attempts=[],spent=0,remaining=12))
        return dict(authority='user',reference='unit-test allocation, no real device',scope=str(self.root),cuda_visible_devices='unit-test')

    def test_no_allocation_does_not_spend(self):
        self.init_ledger()
        with self.assertRaises(ValueError):reserve_attempt(self.root,'C0','imagewam',None)
        self.assertEqual(json.loads((self.root/'budget_ledger.json').read_text())['spent'],0)

    def test_reservation_survives_error_and_forbids_retry(self):
        grant=self.init_ledger()
        number=reserve_attempt(self.root,'C0','imagewam',grant)
        update_attempt(self.root,number,status='technical_exception')
        with self.assertRaisesRegex(ValueError,'no automatic retry'):reserve_attempt(self.root,'C0','imagewam',grant)
        self.assertEqual(json.loads((self.root/'budget_ledger.json').read_text())['spent'],1)

    def test_pilot_gate_and_hard_limit(self):
        grant=self.init_ledger()
        with self.assertRaisesRegex(ValueError,'Pilot'):reserve_attempt(self.root,'C1','imagewam',grant)
        dump(self.root/'pilot_acceptance.json',dict(protocol_pass=True,visual_review_pass=True,resource_cost_review_pass=True))
        for i in range(6):
            for m in ('imagewam','geoeffect'):reserve_attempt(self.root,f'C{i}',m,grant)
        with self.assertRaisesRegex(ValueError,'hard limit'):reserve_attempt(self.root,'C0','imagewam',grant)
        self.assertEqual(json.loads((self.root/'budget_ledger.json').read_text())['remaining'],0)

    def test_selection_determinism_and_diversity(self):
        pool=[]
        for j,group in enumerate(['effect_only_success','both_success','image_only_success']):
            for i in range(8):
                pool.append(dict(case_id=f'{j}_{i}',formal_eligible=True,outcome_group=group,
                    axis='Camera Viewpoints' if i<7 else 'Robot Initial States',suite=str(i%4),
                    original_task_id=i,config_id=j*100+i,evaluation_seed=42))
        first=selected_candidates(pool)
        self.assertEqual(first,selected_candidates(list(reversed(pool))))
        self.assertEqual(len(first),6)
        self.assertEqual(sum(r['outcome_group']=='effect_only_success' for r in first),4)
        self.assertEqual(len({(r['suite'],r['config_id']) for r in first}),6)

    def test_nonempty_output_refused(self):
        r=self.recorder();r.reset();r.set_init_state(self.state)
        with self.assertRaises(FileExistsError):self.recorder()

    def test_minimal_config_diff(self):
        a={'seed':42,'EVALUATION':{'task_id':2,'output_dir':'old'}}
        b={'seed':42,'EVALUATION':{'task_id':2,'output_dir':'new'}}
        self.assertEqual([r['field'] for r in config_diff(a,b)],['EVALUATION.output_dir'])

    def test_composer_terminated_cell_never_reads_or_repeats_image(self):
        from scripts.analysis import compose_figure3_captures as compose
        with patch.object(compose,'display_frame',side_effect=AssertionError('must not read a frame')):
            tile=compose.cell(self.root,'agentview',None,80,30,'imagewam',False)
        self.assertEqual(tile.size,(360,404))

    def test_composer_uniform_roi_bounds(self):
        from scripts.analysis.compose_figure3_captures import valid_roi
        self.assertEqual(valid_roi([2,3,100,110],256,256),[2,3,100,110])
        for roi in [[-1,0,100,100],[1,2,300,80],[10,10,5,20]]:
            with self.assertRaises(ValueError):valid_roi(roi,256,256)

    def test_existing_cpu_video_encoder_and_endpoint_decode(self):
        from scripts.analysis.compose_figure3_captures import encode
        frames=[Image.new('RGB',(32,32),(k*80,20,30)) for k in range(3)]
        result=encode(self.root/'toy.mp4',iter(frames),24)
        self.assertEqual(result['frames'],3)
        self.assertTrue(result['first_and_last_decode_pass'])


if __name__=='__main__':
    unittest.main()
