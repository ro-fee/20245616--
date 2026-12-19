import unittest

import numpy as np

from benchmark import assess
from objects import read_rgb
from synthetic import board
from vision import Sequence, Vision, xyz_mm


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = Vision()
        cls.image, cls.gt = board(15000, rgb_test=True)

    def test_duplicate(self):
        self.assertEqual(self.detector.process(self.image)["state"], "ambiguous")

    def test_rgb(self):
        res = self.detector.process(self.image, color="green")
        self.assertEqual(assess(res, self.gt)["success"], 1)
        self.assertGreater(res["target"]["rgb"][1], res["target"]["rgb"][0])
        self.assertEqual(
            self.detector.process(self.image, color="red")["state"], "missing"
        )

    def test_no_card(self):
        im = self.image.copy()
        im[:190] = 210
        self.assertEqual(self.detector.process(im)["state"], "need_card")
        self.assertEqual(
            self.detector.process(im, task="cube", color="green")["state"], "selected"
        )

    def test_task_conflict(self):
        self.assertEqual(
            self.detector.process(self.image, task="cylinder")["state"],
            "conflicting_cards",
        )

    def test_unknown(self):
        im = self.image.copy()
        im[:190] = 255
        im[25:160, 150:285] = 0
        im[35:150, 160:275] = 255
        im[45:140, 170:265] = 0
        self.assertIsNone(self.detector.process(im)["task"])

    def test_empty(self):
        self.assertIsNone(self.detector.process(np.zeros_like(self.image))["target"])

    def test_color_reject(self):
        self.assertEqual(
            read_rgb(np.full((15, 15, 3), 120, np.uint8), np.ones((15, 15), np.uint8))[
                "color"
            ],
            "unknown",
        )

    def test_depth(self):
        depth = np.full((50, 50), 500, np.uint16)
        seg = np.full((11, 11), 255, np.uint8)
        self.assertEqual(
            xyz_mm(depth, seg, (10, 20, 21, 31), (100, 100, 25, 25)),
            [-50.0, 0.0, 500.0],
        )
        depth[:] = 0
        self.assertIsNone(xyz_mm(depth, seg, (10, 20, 21, 31), (100, 100, 25, 25)))

    def test_empty_depth(self):
        out = self.detector.process(
            self.image,
            color="green",
            depth=np.zeros((400, 640)),
            intrinsics=(500, 500, 320, 200),
        )
        self.assertEqual(out["state"], "bad_depth")
        self.assertIsNone(out["target"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.detector.process(self.image, roi=[-1, 0, 4, 6])
        with self.assertRaises(ValueError):
            self.detector.process(self.image, depth=np.zeros((4, 5)))

    def test_temporal(self):
        s = Sequence(self.detector, frames=3, ttl=3)
        no_card = self.image.copy()
        no_card[:190] = 210
        for _ in range(2):
            self.assertIsNone(s.step(self.image, color="green")["target"])
        self.assertIsNotNone(s.step(self.image, color="green")["target"])
        self.assertIsNotNone(s.step(no_card, color="green")["target"])
        s.step(no_card, color="green")
        self.assertIsNone(s.step(no_card, color="green")["target"])

    def test_cylinder(self):
        im, _gt = board(15000)
        out = self.detector.process(im[190:], task="cylinder")
        self.assertEqual(out["target"]["label"], "cylinder")

    def test_no_reuse_after_gap(self):
        s = Sequence(self.detector)
        for _ in range(4):
            s.step(self.image, color="green")
        s.step(np.zeros_like(self.image), color="green")
        self.assertIsNone(s.step(self.image, color="green")["target"])


if __name__ == "__main__":
    unittest.main()
