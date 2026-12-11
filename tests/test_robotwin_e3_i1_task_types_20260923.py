import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/analysis'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('task_types', SCRIPTS/'analyze_robotwin_e3_i1_task_types_20260923.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TaskTypesTest(unittest.TestCase):
    def test_taxonomy_partition(self):
        mapping = module.taxonomy()
        self.assertEqual(len(mapping), 50)
        self.assertEqual(sum(len(v[1]) for v in module.GROUPS.values()), 50)
        self.assertEqual(mapping['shake_bottle'], 'shake')
        self.assertEqual(mapping['put_object_cabinet'], 'transport_place')
        self.assertEqual(mapping['open_microwave'], 'articulated')

    def test_aggregation_and_swap(self):
        row=dict(e3_clean_success=80, i1_clean_success=70, clean_delta_pp=10,
                 e3_random_success=10, i1_random_success=20, random_delta_pp=-10)
        self.assertEqual(module.aggregate([row], 'clean')['delta_pp'], 10)
        self.assertEqual(module.aggregate([row], 'average')['delta_pp'], 0)
        swapped=dict(e3_clean_success=70, i1_clean_success=80, clean_delta_pp=-10,
                     e3_random_success=20, i1_random_success=10, random_delta_pp=10)
        for phase in ('clean','random','average'):
            a=module.aggregate([row],phase);b=module.aggregate([swapped],phase)
            self.assertEqual(a['delta_pp'], -b['delta_pp'])
            self.assertEqual(a['e3_wins'],b['i1_wins'])

    def test_identical_results(self):
        row=dict(e3_clean_success=50,i1_clean_success=50,clean_delta_pp=0,
                 e3_random_success=5,i1_random_success=5,random_delta_pp=0)
        a=module.aggregate([row],'average')
        self.assertEqual(a['ties'],1)
        self.assertEqual(a['delta_pp'],0)

    def test_duplicate_and_missing_index(self):
        row=dict(episode_idx=0,seed=42,success=True)
        with self.assertRaises(ValueError):
            module.validate_rows([row,row], 'toy')
        with self.assertRaises(ValueError):
            module.validate_rows([row,dict(episode_idx=2,seed=43,success=False)], 'toy')

    def test_recovery_packet_selection(self):
        self.assertIn('random-recovery', str(module.packet('e3',4,'random')))
        self.assertNotIn('random-recovery', str(module.packet('e3',4,'clean')))


if __name__=='__main__':
    unittest.main()
