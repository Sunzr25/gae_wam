import unittest

from scripts.analysis.prepare_robotwin_closed_loop_gallery import category, index_unique, schedules, validate_roi


class OfflineGalleryTest(unittest.TestCase):
    def test_four_outcome_categories(self):
        self.assertEqual([category(i, e) for i, e in [(True, True), (False, True), (True, False), (False, False)]],
                         ["both_success", "only_effectwam", "only_imagewam", "both_failure"])
        with self.assertRaises(ValueError):
            category(None, True)

    def test_duplicate_is_not_success_selected(self):
        row = dict(phase="clean", task="handover_block", evaluation_seed=42, scene_seed=4300012)
        with self.assertRaises(ValueError):
            index_unique([dict(row, success=False), dict(row, success=True)])

    def test_seed_and_condition_are_part_of_key(self):
        row = dict(phase="clean", task="handover_block", evaluation_seed=42, scene_seed=4300012)
        self.assertEqual(len(index_unique([row, dict(row, evaluation_seed=43), dict(row, phase="random")])), 3)

    def test_termination_not_repeated_frame(self):
        s = schedules([799, 274])
        self.assertEqual(s["control_aligned"], [[0, 137, 274, 536, 799], [0, 137, 274, None, None]])
        self.assertEqual(s["relative_progress"][1][-1], 274)
        self.assertEqual(s["relative_progress"][0][-1], 799)

    def test_roi_bounds(self):
        validate_roi([0, 0, 320, 240])
        for roi in [[-1, 0, 320, 240], [0, 0, 321, 240], [3, 0, 2, 1]]:
            with self.assertRaises(ValueError):
                validate_roi(roi)


if __name__ == "__main__":
    unittest.main()
