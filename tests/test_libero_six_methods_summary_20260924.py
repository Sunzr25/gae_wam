import unittest
from collections import Counter

from scripts.analysis.summarize_libero_six_methods_20260924 import (
    AXES, BENCHMARKS, METHODS, SEEDS, cell, discover, get_total, original_tasks, plus_labels,
)


class SummaryTest(unittest.TestCase):
    def test_all_36_sources_are_unique(self):
        sources, _ = discover()
        self.assertEqual(set(sources), {(b,s,m) for b in BENCHMARKS for s in SEEDS for m in METHODS})
        identities = {(p.stat().st_dev,p.stat().st_ino) for p in sources.values()}
        self.assertEqual(len(identities),36)

    def test_original_task_and_axis_mapping(self):
        labels = plus_labels(original_tasks())
        self.assertEqual(len(labels),10030)
        self.assertEqual(Counter(v['category'] for v in labels.values()), AXES)
        self.assertEqual(len({(suite,v['original_task_id']) for (suite,_),v in labels.items()}),40)

    def test_pooled_counts_not_mean_of_percentages(self):
        data={('LIBERO-Plus',42,'ImageWAM'):{('overall','overall'):[1,10]},
              ('LIBERO-Plus',43,'ImageWAM'):{('overall','overall'):[9,100]}}
        self.assertEqual(get_total(data,'LIBERO-Plus',[42,43],'ImageWAM'),(10,110))
        self.assertEqual(cell(10,110),'9.091% (10/110)')

    def test_method_identities_not_confused(self):
        self.assertNotEqual(METHODS['EffectWAM'],METHODS['FullAlign'])
        self.assertIn('grounding-only',METHODS['Grounding-only'])
        self.assertTrue(METHODS['2D-only'].endswith('seed42-r2'))


if __name__=='__main__':unittest.main()
