"""GPU와 웹캠 없이 교차, 가림, 개인별 보정 및 검증을 재현한다."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

from engine import GazeService, MultiPersonTracker, angular_rms, _CamGrabber, gaze_local_angles
from geometry import angles_of, hit_test_3d, ray_from_angles
from gaze_calib import apply_mapping
from multiview import Cam
from side_profile import SideProfile, fit_side_profile
from windows_camera import resolve_camera

ZONE = dict(name="A", x=0, y=0, d=0, w=30, h=40)


def observation(x, yaw=0, score=.99, depth=160):
    return dict(H=np.array([float(x), 0., float(depth)]), r=ray_from_angles(yaw, 0),
                best_cam=0, members=[dict(score=score)])


class TrackingTests(unittest.TestCase):
    def test_named_camera_follows_reordering_and_fails_closed(self):
        with patch('windows_camera.camera_names', return_value=['Built-in', 'External']):
            self.assertEqual(resolve_camera('external'), 1)
        with patch('windows_camera.camera_names', return_value=['External', 'Built-in']):
            self.assertEqual(resolve_camera('External'), 0)
        for names in (['Built-in'], ['External', 'External']):
            with patch('windows_camera.camera_names', return_value=names):
                with self.assertRaises(ValueError):
                    resolve_camera('External')

    def test_named_camera_does_not_try_another_backend(self):
        with patch('engine.cv2.VideoCapture') as factory:
            factory.return_value.isOpened.return_value = False
            device = _CamGrabber(1, named=True)
            self.assertFalse(device.ok)
            factory.assert_called_once()
            factory.return_value.release.assert_called_once()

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

    def test_fit_side_angles_only_uses_valid_side_pairs(self):
        labels = [(50, 30), (-60, -36)]
        model = fit_side_profile(labels)
        self.assertEqual(model, fit_side_profile(labels + [(10, 5), (43, -40), (95, 12)]))
        with self.assertRaises(ValueError):
            fit_side_profile([(60, -30), (22, 20)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            self.assertIsNone(SideProfile.load(path))
            model.save(path)
            self.assertEqual(SideProfile.load(path), model)
            path.write_text('{"gain": 0.8, "offset": -100}', encoding='utf8')
            self.assertIsNone(SideProfile.load(path))

    def test_profile_preserves_eye_motion_and_front_views(self):
        profile = fit_side_profile([(50, 30), (-60, -36)])
        def estimate(gaze, head, enabled=True, model=profile):
            return gaze_local_angles(np.radians(gaze), 0, head_yaw=head, head_pitch=0,
                                     side_assist=enabled, side_profile=model)[0]

        for gaze, head in [(0, 40), (30, 10), (50, -35), (50, None), (50, 80)]:
            self.assertEqual(estimate(gaze, head), estimate(gaze, head, model=None))
        self.assertEqual(estimate(50, 40, False), estimate(50, 40, False, None))
        values = [estimate(i, 40) for i in range(75)]
        self.assertTrue(np.all(np.diff(values)>0))
        self.assertAlmostEqual(estimate(-50, -40), -estimate(50, 40))
        self.assertLess(estimate(50, 40), estimate(50, 40, model=None))

    def test_same_profile_tracks_different_targets_in_both_directions(self):
        # Fixed head, moving eyes, arbitrary targets. No time or zone identifiers reach the mapping.
        model = fit_side_profile([(50, 30), (-65, -40)])
        for sign in (-1, 1):
            for order in [(0, 1), (1, 0)]:
                zones = [dict(ZONE, x=sign*x, w=14, name=label)
                         for x, label in [(35, "inner"), (58, "outer")]]
                tracker = MultiPersonTracker(zones, tol_deg=0)
                for phase, index in enumerate(order):
                    raw = sign * [40, 52][index]
                    yaw, pitch = gaze_local_angles(np.radians(raw), 0, head_yaw=sign*40,
                                                   head_pitch=0, side_assist=True, side_profile=model)
                    for frame in range(45):
                        person = observation(0, yaw=yaw, depth=100)
                        state = tracker.step([person], [], (45*phase+frame)/30)
                    self.assertEqual(state["people"][0]["looking_at"], zones[index]["name"])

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

    def test_panel_scale_with_held_out_lower_corner(self):
        # Simulate a known scale error. The bottom-left probe is never used to fit.
        service = GazeService()
        zones = [dict(name=str(i), x=x, y=-56, d=-3, w=28, h=118)
                 for i, x in enumerate([-28, 0, 28])]
        service.configure_scene(zones)
        tracker = service.tracker
        tracker.step([observation(0)], service.cams, 0)
        person = tracker.visitors[1]
        head = np.array([0., -23., 160.])

        def measured(point):
            yaw, pitch = angles_of(np.asarray(point) - head)
            return yaw*1.3+2, pitch*1.3-3

        def hit(point):
            ray = ray_from_angles(*apply_mapping(person.mapping, *measured(point)))
            return hit_test_3d(head, ray, zones, tol_deg=0)[0]

        probe = [-38, -109, -3]
        for index, point in [(None, [0, 0, 0]), (0, [-28, -56, -3]), (2, [28, -56, -3])]:
            raw = ray_from_angles(*measured(point))
            service._finish_calib(dict(person=1, kind='lens' if index is None else 'zone',
                                       target=str(index), frames=10, samples=[(head, raw, raw)]*10))
            if index is None:
                self.assertIsNone(hit(probe))
        self.assertEqual(hit(probe)['name'], '0')
        self.assertIsNone(hit([-50, -122, -3]))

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
