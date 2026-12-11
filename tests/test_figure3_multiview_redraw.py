import unittest

from scripts.analysis.redraw_figure3_multiview import verify_same_step


class MultiCameraIdentityTest(unittest.TestCase):
    def row(self, camera, **kw):
        return dict(dict(case_id="same_case", method="imagewam", source_step=30, training_seed=42,
                         evaluation_seed=44, checkpoint="same_policy.pt", camera=camera), **kw)

    def test_valid_two_cameras(self):
        verify_same_step([self.row("agentview"), self.row("robot0_eye_in_hand")])

    def test_valid_three_cameras(self):
        verify_same_step([self.row(c) for c in ("head_camera", "left_camera", "right_camera")])

    def test_reject_time_method_seed_checkpoint_mismatch(self):
        for change in (dict(source_step=31), dict(method="effectwam"), dict(evaluation_seed=43),
                       dict(checkpoint="different.pt"), dict(case_id="other_case")):
            with self.assertRaises(ValueError):
                verify_same_step([self.row("agentview"), self.row("wrist", **change)])

    def test_reject_main_view_duplicated_as_wrist(self):
        with self.assertRaises(ValueError):
            verify_same_step([self.row("agentview"), self.row("agentview")])


if __name__ == "__main__":
    unittest.main()
