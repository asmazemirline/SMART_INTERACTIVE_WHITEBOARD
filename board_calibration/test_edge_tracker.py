"""test_edge_tracker.py - SIMULATED tests (synthetic camera images; NOT a hardware validation).

    python3 -B board_calibration/test_edge_tracker.py

The board image is warped with a KNOWN perspective (as if filmed), so the true homography is
known and the error of the found H can be measured in board pixels.
"""
import os
import sys
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import edge_tracker as et  # noqa: E402
from live_test import W, H, platform_image  # noqa: E402

DARK_ROOM = (12, 12, 14)
START = np.float32([(300, 160), (980, 170), (990, 560), (290, 550)])
POSES = {"front": [(140, 80), (1140, 80), (1140, 640), (140, 640)],
         "far": [(420, 240), (860, 240), (860, 488), (420, 488)],
         "left angle": [(200, 60), (1100, 160), (1100, 560), (200, 680)],
         "tilt": [(260, 150), (1020, 150), (1180, 650), (100, 650)],
         "rotation": [(230, 40), (1180, 160), (1100, 700), (150, 580)]}


def filmed(board, quad, background=DARK_ROOM, noise=2.0, blur=1.0, seed=0, size=(1280, 720)):
    """Camera image of `board` whose corners appear at `quad`; returns (frame, true camera->board H)."""
    src = np.float32([(-0.5, -0.5), (W - 0.5, -0.5), (W - 0.5, H - 0.5), (-0.5, H - 0.5)])
    to_cam = cv2.getPerspectiveTransform(src, np.float32(quad))
    frame = np.empty((size[1], size[0], 3), np.uint8)
    frame[:] = background
    frame = cv2.warpPerspective(board, to_cam, size, dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
    if blur:
        frame = cv2.GaussianBlur(frame, (0, 0), blur)
    rng = np.random.default_rng(seed)
    frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame, np.linalg.inv(to_cam)


def true_error(Hm, truth):
    """Largest error (board px) of H on a grid of board points."""
    grid = [(x, y) for x in np.linspace(0, W, 9) for y in np.linspace(0, H, 6)]
    cam = et.apply_h(np.linalg.inv(truth), grid)
    return float(np.max(np.hypot(*(et.apply_h(Hm, cam) - et.apply_h(truth, cam)).T)))


def path(steps, shift):
    return [START + np.float32(shift) * k for k in range(steps)]


class EdgeTrackerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards = {"white": np.full((H, W, 3), 255, np.uint8),
                      "light": platform_image("light"), "dark": platform_image("dark")}

    def test_full_search_every_pose(self):
        for name in ("white", "light"):
            for pose, quad in POSES.items():
                with self.subTest(screen=name, pose=pose):
                    frame, truth = filmed(self.boards[name], quad, background=(175, 178, 180))
                    result = et.EdgeDetectorV2().measure(frame)
                    self.assertIsNotNone(result)
                    self.assertLess(true_error(result[0], truth), 4.0)

    def test_tracking_follows_moving_camera(self):
        for name in ("white", "light"):
            t = et.TrackedEdges()
            for k, quad in enumerate(path(8, (14, 6))):
                with self.subTest(screen=name, frame=k):
                    frame, truth = filmed(self.boards[name], quad, seed=k)
                    result = t.measure(frame)
                    self.assertIsNotNone(result)
                    self.assertLess(true_error(result[0], truth), 4.0)
                    if k > 0:
                        self.assertIn("tracked", result[1]["detail"])

    def test_dark_theme_in_dark_room(self):
        t = et.TrackedEdges()
        found = 0
        for k, quad in enumerate(path(6, (10, 4))):
            frame, truth = filmed(self.boards["dark"], quad, background=(4, 4, 5), seed=k)
            result = t.measure(frame)
            if result is not None:
                found += 1
                self.assertLess(true_error(result[0], truth), 4.0)
        self.assertGreaterEqual(found, 4)

    def test_one_side_out_of_view(self):
        t = et.TrackedEdges()
        for k, quad in enumerate(path(10, (40, 0))):       # the right edge leaves the image
            frame, truth = filmed(self.boards["light"], quad, seed=k)
            result = t.measure(frame)
        self.assertGreater(quad[:, 0].max(), 1280)
        self.assertIsNotNone(result)
        self.assertIn("out of view", result[1]["detail"])
        self.assertLess(true_error(result[0], truth), 8.0)

    def test_rejects_white_strip(self):
        strip = [(300, 300), (1000, 300), (1000, 440), (300, 440)]   # 5:1, not a 16:9 screen
        frame, _ = filmed(self.boards["white"], strip)
        self.assertIsNone(et.TrackedEdges().measure(frame))

    def test_calibrator_to_board(self):
        cal = et.BoardCalibrator(smoothing=0.0)
        frame, truth = filmed(self.boards["light"], POSES["left angle"])
        self.assertIsNotNone(cal.update(frame, now=0.0))
        cam_point = et.apply_h(np.linalg.inv(truth), [(640, 360)])
        np.testing.assert_allclose(cal.to_board(cam_point)[0], (640, 360), atol=3.0)

    def test_freeze_keeps_h_until_resumed(self):
        cal = et.BoardCalibrator(smoothing=0.0)
        a, truth_a = filmed(self.boards["light"], POSES["front"])
        b, truth_b = filmed(self.boards["light"], POSES["left angle"])
        cal.update(a, now=0.0)
        cal.freeze()
        h_frozen = cal.H.copy()
        self.assertIs(cal.update(b, now=0.1), cal.H)
        np.testing.assert_allclose(cal.H, h_frozen)                  # camera moved, H not updated
        self.assertIn("FROZEN", cal.status()[0])
        cal.unfreeze()
        cal.update(b, now=0.2)
        self.assertLess(true_error(cal.H, truth_b), 4.0)            # follows again

    def test_lost_after_tolerance(self):
        cal = et.BoardCalibrator(tolerance=0.3)
        frame, _ = filmed(self.boards["light"], POSES["front"])
        cal.update(frame, now=0.0)
        empty = np.full_like(frame, 10)
        self.assertIsNotNone(cal.update(empty, now=0.2))             # held
        self.assertIn("HELD", cal.status()[0])
        self.assertIsNone(cal.update(empty, now=0.5))                # lost: no H returned
        self.assertIn("LOST", cal.status()[0])

    def test_auto_freeze_when_camera_still(self):
        cal = et.BoardCalibrator(auto_freeze=1.0)
        for k in range(15):
            frame, _ = filmed(self.boards["light"], POSES["front"], seed=k, noise=0.5)
            cal.update(frame, now=0.1 * k)
        self.assertTrue(cal.frozen)
        self.assertEqual(cal.frozen_by, "auto")


if __name__ == "__main__":
    unittest.main(verbosity=2)
