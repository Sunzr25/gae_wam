import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analysis.run_mechanism_effect_validation_20260916 import reserve, completed, finish
from scripts.analysis.summarize_mechanism_effect_validation_20260916 import distances, paired_cluster_ci


class EffectValidationTests(unittest.TestCase):
    def test_centroid_errors_and_no_effect(self):
        masks=[]
        for x in [1,3,5,7]:
            a=np.zeros((10,10),bool);a[4,x]=True;masks.append(a)
        self.assertEqual(distances(*masks),dict(visual_px=4.,action_px=2.,closure_px=2.,zero_effect_px=6.))

    def test_empty_mask_explicit_missing(self):
        a=np.zeros((10,10),bool)
        self.assertTrue(all(v is None for v in distances(a,a,a,a).values()))

    def test_cluster_reverse_and_identical(self):
        rows=[]
        for suite in ['a','b']:
            for task in range(3):
                for phase in range(2):
                    for m in ['effectwam','imagewam']:
                        rows.append(dict(suite=suite,task=task,identity=f'{suite}_{task}_{phase}',method=m,
                                         error=task+phase+(1 if m=='imagewam' else 0)))
        result=paired_cluster_ci(rows,'error','imagewam',samples=500)
        self.assertEqual(result['n'],12);self.assertEqual(result['contributing_tasks'],6)
        self.assertEqual(result['ci95'],[1.,1.])
        for r in rows:r['method']='imagewam' if r['method']=='effectwam' else 'effectwam'
        reverse=paired_cluster_ci(rows,'error','imagewam',samples=500)
        self.assertEqual(reverse['gain'],-result['gain']);self.assertEqual(reverse['ci95'],[-1.,-1.])
        for r in rows:r['error']=0
        self.assertEqual(paired_cluster_ci(rows,'error','imagewam',samples=500)['ci95'],[0.,0.])

    def test_reservation_no_retry_and_plan_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'ledger').mkdir()
            (root/'plan.json').write_text(json.dumps(dict(states=[dict(identity=dict(identity_id='a')),dict(identity=dict(identity_id='b'))],pilot_identity_ids=['a'])))
            ticket=reserve(root,'replay','a','effectwam')
            with self.assertRaises(FileExistsError):reserve(root,'replay','a','effectwam')
            with self.assertRaises(RuntimeError):completed(root,'replay','a','effectwam')
            with self.assertRaises(ValueError):reserve(root,'future','unknown','effectwam')
            with self.assertRaises(ValueError):reserve(root,'replay','b','demo_repeat')
            finish(ticket,status='complete')
            self.assertTrue(completed(root,'replay','a','effectwam'))


if __name__=='__main__':unittest.main()
