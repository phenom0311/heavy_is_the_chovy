"""GPU와 웹캠 없이 교차, 가림, 개인별 보정 및 검증을 재현한다."""
import unittest
from unittest.mock import Mock, patch
import numpy as np

from engine import GazeService, MultiPersonTracker, angular_rms, _CamGrabber, gaze_local_angles
from geometry import ray_from_angles
from multiview import Cam

ZONE = dict(name="A", x=0, y=0, d=0, w=30, h=40)


def observation(x, yaw=0, score=.99, depth=160):
    return dict(H=np.array([float(x), 0., float(depth)]), r=ray_from_angles(yaw, 0),
                best_cam=0, members=[dict(score=score)])


class TrackingTests(unittest.TestCase):
    def test_strict_border_disables_sticky_target(self):
        # 직전 구역의 가장자리 바깥 약 1도로 옮겨도 0도 판정에서는 즉시 제외한다.
        tracker = MultiPersonTracker([ZONE], tol_deg=0)
        for i in range(26):
            state = tracker.step([observation(0, yaw=5)], [], i/30)
        self.assertEqual(state["people"][0]["looking_at"], "A")
        for i in range(26, 86):
            state = tracker.step([observation(0, yaw=6.3)], [], i/30)
        self.assertIsNone(state["people"][0]["looking_at"])
        self.assertIsNone(state["people"][0]["hit_cm"])
        self.assertTrue(all(abs(h["p"][0]) <= 15 for h in state["heatmap"]))

    def test_profile_guard_and_symmetry(self):
        for gy, hy in [(15, 27), (60, None), (55, -31), (50, 7), (50, 80)]:
            args = (np.radians(gy), np.radians(3), False, False, hy, 6)
            np.testing.assert_allclose(gaze_local_angles(*args), gaze_local_angles(*args, side_assist=True))
        for sign in (-1, 1):
            y, p = gaze_local_angles(np.radians(60*sign), np.radians(10), head_yaw=30*sign,
                                     head_pitch=0, side_assist=True)
            self.assertTrue(30 < y*sign < 60)
            self.assertTrue(0 < p < 10)

    def test_jitter_ignores_ray_length(self):
        ray = np.array([.05, 0, -.99])
        self.assertLess(angular_rms([ray, ray*2]), .00001)
        self.assertAlmostEqual(angular_rms([ray_from_angles(i, 0) for i in [-3, 3]]), 3.)

    def test_disconnected_camera(self):
        with patch("engine.open_cam_capture", return_value=None):
            grabber = _CamGrabber(0)
        image = np.full((48, 64, 3), 170, dtype=np.uint8)
        grabber._latest = (10., image)
        self.assertIs(grabber.snapshot(10.1)[1], image)
        self.assertEqual(grabber.snapshot(10.4), (0., None))

        service = GazeService()
        service.configure_scene([ZONE], [
            dict(name="CAM0", x=0, y=0, d=0), dict(name="CAM1", x=40, y=0, d=0)
        ])
        service._detector = Mock(use_cuda=False)
        service._detector.detect.return_value = []
        state = service.process_frames([None, image], now=1.)
        self.assertEqual(state["offline_cams"], ["CAM0"])
        self.assertTrue(service.latest_preview_jpg)
        service.tracker.step([observation(0)], service.cams, now=1.1)
        state = service.process_frames([None, None], now=1.8)
        self.assertEqual(state["active_count"], 0)
        self.assertEqual(state["offline_cams"], ["CAM0", "CAM1"])
        self.assertIsNone(service.latest_preview_jpg)
        self.assertEqual(service._detector.detect.call_count, 1)
        self.assertFalse(service.process_frames([image, image], now=2.)["offline_cams"])

    def test_head_is_independent_of_gaze(self):
        tracker = MultiPersonTracker([ZONE])
        item = observation(0)
        direction = [.5, 0., -.866]
        item["members"] = [dict(cam=1, score=.95), dict(cam=0, score=.99, head_dir=direction)]
        for i in range(12):
            result = tracker.step([item], [Cam("CAM0"), Cam("CAM1")], i/30)
        person = result["people"][0]
        self.assertEqual(person["head_dir"], direction)
        self.assertEqual(person["looking_at"], "A")
        self.assertEqual(person["ray"], [0., 0., -1.])

    def test_video_heat_not_duplicated_by_rounding(self):
        service = GazeService()
        cap = Mock()
        cap.get.side_effect = [30., 4.]
        cap.read.side_effect = [(True, np.zeros((4, 4, 3)))]*4 + [(False, None)]
        heat = [dict(p=[0, 0, 0], z="A", t=.07)]
        service.process_frames = Mock(side_effect=[
            dict(people=[], totals={}, active_count=0, heatmap=heat if i>=2 else []) for i in range(4)
        ])
        with patch("engine.cv2.VideoCapture", return_value=cap):
            result = service.analyze_video_file("sample.mp4", sample_fps=30)
        self.assertEqual([h for f in result["frames"] for h in f["heat"]], heat)
        cap.release.assert_called_once()

    def test_crossing(self):
        tracker = MultiPersonTracker([ZONE])
        for i in range(55):
            group = [observation(-80 + i*3, depth=170), observation(80 - i*3, depth=176)]
            group += [observation(50*j - 125, depth=270) for j in range(6)]
            if i % 2:
                group.reverse()
            result = tracker.step(group, [Cam("CAM0")], i/30)
        self.assertEqual(result["total_visitors"], 8)
        self.assertGreater(result["people"][0]["pos_cm"][0], 50)
        self.assertLess(result["people"][1]["pos_cm"][0], -50)

    def test_occlusion(self):
        tracker = MultiPersonTracker([ZONE])
        for i in range(20):
            tracker.step([observation(0)], [], i/30)
        dwell = tracker.totals["A"]
        state = tracker.step([], [], .95)
        self.assertEqual(state["active_count"], 0)
        self.assertEqual(dwell, tracker.totals["A"])
        self.assertIsNone(state["people"][0]["looking_at"])
        state = tracker.step([observation(0, score=.55)], [], 1)
        self.assertEqual(state["people"][0]["id"], 1)
        self.assertEqual(tracker.totals["A"], dwell)
        self.assertEqual(tracker.step([observation(0)], [], 4)["people"][0]["id"], 2)

    def test_personal_calibration(self):
        service = GazeService()
        service.configure_scene([ZONE])
        tr = service.tracker
        tr.step([observation(0, 12), observation(70)], service.cams, 0)
        v = tr.visitors[1]
        job = dict(person=1, kind="lens", frames=10, target="A",
                   samples=[(v.H, v.base_ray, v.r)] * 10)
        service._finish_calib(job)
        self.assertIsNone(tr.visitors[2].mapping)
        for i in range(1, 20):
            tr.step([observation(0, 12), observation(70)], service.cams, i/30)
        result = service._finish_verify({**job, "samples": [(v.H, v.base_ray, v.r)] * 10})
        self.assertEqual(result["hit_rate"], 100)
        self.assertEqual(result["before"]["hit_rate"], 0)
        self.assertFalse(service._finish_verify({**job, "frames": 50})["ok"])


if __name__ == "__main__":
    unittest.main()
