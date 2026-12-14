"""GPU 없이 영상 복원 정책, 좌표, 중단 및 정리 경로 확인."""
import tempfile
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

if __package__:
    from . import multiview_worker as worker, multiview_recon as mv
else:
    import multiview_worker as worker
    import multiview_recon as mv


class WorkerTests(unittest.TestCase):
    def test_vram_budget(self):
        gib = 1024**3
        self.assertEqual([worker.view_limit(free*gib, 8*gib, True)
                          for free in (3, 4.6, 5.2, 6.1)], [1, 2, 4, 8])
        self.assertEqual(worker.view_limit(7*gib, 8*gib, False), 1)
        self.assertEqual(worker.view_limit(10*gib, 12*gib, False), 3)

    def test_keep_reference_and_spread(self):
        paths = [5, 1, 2, 3, 4, 6, 7, 8]
        self.assertEqual(worker.choose_views(paths, 8), paths)
        self.assertEqual(worker.choose_views(paths, 4), [5, 1, 4, 8])
        self.assertEqual(worker.choose_views(paths, 1), [5])

    def test_stop_own_worker_on_timeout_or_request(self):
        for case in ("quick", "total", "stalled"):
            proc, quick = Mock(), Event()
            proc.poll.return_value = None
            if case == "quick":
                quick.set()
            with self.subTest(case=case), patch.object(worker.sys, "platform", "linux"):
                with self.assertRaisesRegex(worker.SingleView, "빠른" if case == "quick" else "시간 초과"):
                    worker.supervise(proc, Mock(), Mock(), quick, timeout=0 if case == "total" else 120,
                                     stall=0 if case == "stalled" else 75)
                proc.kill.assert_called_once()
                proc.wait.assert_called_once()

    def test_worker_exit(self):
        for code, reason in [(0, ""), (2, "메모리"), (1, "실패")]:
            proc = Mock(returncode=code)
            proc.poll.return_value = code
            if reason:
                with self.assertRaisesRegex(worker.SingleView, reason):
                    worker.supervise(proc, Mock(), Mock(), Event())
            else:
                worker.supervise(proc, Mock(), Mock(), Event())
            proc.kill.assert_not_called()

    def test_no_crop_or_padding_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            for h, w in [(1280, 720), (720, 1280), (1059, 1059)]:
                path = Path(tmp) / "frame.png"
                Image.new("RGB", (w, h)).save(path)
                rh, rw = mv._input_shape(h, w)
                y, x = (518-rh)//2, (518-rw)//2
                world = np.zeros((1, 518, 518, 3), np.float32)
                world[:, :, :, 2] = 1
                conf = np.full(world.shape[:3], np.nan)
                conf[:, y:y+rh, x:x+rw] = np.arange(rh*rw).reshape(rh, rw)
                r = mv.assemble(world, conf, np.zeros_like(world), path, keep=.99)
                self.assertEqual(r["img"].shape[:2], (h, w))
                self.assertTrue(r["valid"][-1, -1])
                self.assertGreater(r["valid"].mean(), .98)

    def test_both_camera_rotations_map_back_to_portrait(self):
        h, w = 7, 4
        y, x = np.mgrid[:h, :w].astype("f")
        conf = np.arange(h*w).reshape(1, h, w)
        for turns in (1, -1):
            # Camera coordinates relative to optical centre in the rotated image.
            u = turns * (y - (h-1)/2)
            v = -turns * (x - (w-1)/2)
            points = np.stack([u, v, np.ones_like(u)], axis=-1)[None]
            P = np.float32([[[1, 0, (h-1)/2, 0], [0, 1, (w-1)/2, 0], [0, 0, 1, 0]]])
            world, c, proj = mv._unrotate(np.rot90(points, turns, (1, 2)), np.rot90(conf, turns, (1, 2)), P, turns)
            np.testing.assert_array_equal(c, conf)
            np.testing.assert_allclose(world[0, :, :, 0], x - (w-1)/2)
            np.testing.assert_allclose(world[0, :, :, 1], y - (h-1)/2)
            pixels = np.stack([x.ravel(), y.ravel()], axis=1)
            self.assertAlmostEqual(mv._alignment_error(world, proj, [(0, pixels, pixels)]), 0)
            self.assertGreater(mv._alignment_error(world, proj, [(0, pixels, pixels+3)]), 4)


if __name__ == "__main__":
    unittest.main()
