"""CPU-only temporal/display gates; fixtures are synthetic, never paper assets."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scripts.analysis.libero_replan_attention_video_20260925 import (
    CAMERAS,camera_image,infer,package,prepare,timeline_query,write_new)


class ReplanVideoTests(unittest.TestCase):
    def setUp(self):
        self.queries=[{'query_index':i,'policy_control_step':s} for i,s in enumerate((0,12,24))]

    def test_exact_replan_boundary(self):
        self.assertEqual(timeline_query(self.queries,11,31)['query_index'],0)
        self.assertEqual(timeline_query(self.queries,12,31)['query_index'],1)

    def test_frozen_input_not_future_frame(self):
        for step in range(32):
            q=timeline_query(self.queries,step,31)
            self.assertLessEqual(q['policy_control_step'],step)
            self.assertLess(step-q['policy_control_step'],12)

    def test_terminal_is_included_and_later_frames_not_repeated(self):
        self.assertEqual(timeline_query(self.queries,31,31)['query_index'],2)
        self.assertIsNone(timeline_query(self.queries,32,31))

    def test_duplicate_and_missing_initial_query(self):
        for queries in ([],self.queries[1:],self.queries+[self.queries[-1]]):
            with self.assertRaises(ValueError): timeline_query(queries,15,31)

    def test_camera_orientation_and_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            arrays=[]
            for i,camera in enumerate(CAMERAS):
                arr=(np.arange(36).reshape(3,4,3)+i*80).astype(np.uint8)
                arrays.append(arr)
                (root/camera).mkdir()
                Image.fromarray(arr).save(root/camera/'000030.png')
            expected=np.concatenate([a[::-1,::-1] for a in arrays],axis=1)
            np.testing.assert_array_equal(np.asarray(camera_image(root,30)),expected)

    def test_refuse_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            write_new(out/'existing.json',{'preserve':True})
            with self.assertRaises(FileExistsError): prepare(out)
            with self.assertRaises(FileExistsError): write_new(out/'existing.json',{})

    def test_gpu_allocation_gate_precedes_model_import(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            write_new(out/'grant.json',{'authority':'unknown'})
            with self.assertRaisesRegex(RuntimeError,'allocation'):
                infer(out,'no-case','imagewam',out/'grant.json')

    def test_no_placeholder_video_delivery(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError,'No verified attention video'):
                package(Path(temp))

    def test_new_capture_two_attempt_budget_and_no_retry(self):
        from scripts.analysis.capture_libero_replan_attention_20260925 import CASE, reserve_pair
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp).resolve()
            grant=dict(authority='user',reference='test approval',scope=str(out),cuda_visible_devices='test-gpu')
            write_new(out/'budget_ledger.json',dict(hard_episode_limit=2,attempts=[],spent=0,remaining=2))
            with patch.dict('os.environ',CUDA_VISIBLE_DEVICES='test-gpu'):
                self.assertEqual(reserve_pair(out,CASE,'imagewam',grant),1)
                with self.assertRaisesRegex(ValueError,'no retry'): reserve_pair(out,CASE,'imagewam',grant)
                self.assertEqual(reserve_pair(out,CASE,'geoeffect',grant),2)
                with self.assertRaisesRegex(ValueError,'exhausted'): reserve_pair(out,CASE,'geoeffect',grant)
            ledger=json.loads((out/'budget_ledger.json').read_text())
            self.assertEqual(ledger['remaining'],0)
            self.assertEqual(len(ledger['attempts']),2)

    def test_new_capture_rejects_other_candidate_or_device(self):
        from scripts.analysis.capture_libero_replan_attention_20260925 import CASE, reserve_pair
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp).resolve()
            with self.assertRaisesRegex(ValueError,'approved pair'): reserve_pair(out,'another-case','imagewam',{})
            grant=dict(authority='user',reference='test',scope=str(out),cuda_visible_devices='test-gpu')
            with patch.dict('os.environ',CUDA_VISIBLE_DEVICES='other-gpu'):
                with self.assertRaisesRegex(ValueError,'mismatch'): reserve_pair(out,CASE,'imagewam',grant)


if __name__=='__main__': unittest.main()
