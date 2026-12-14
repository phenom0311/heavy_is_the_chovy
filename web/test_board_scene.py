"""정합된 조각과 포스터 판정 면을 원본 영상 없이 검사한다."""
import base64
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

from board_scene import BOARDS, load_scene

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parent / "booth_vision" / "common"))
from geometry import hit_test_3d


def image(item):
    return cv2.imdecode(np.frombuffer(base64.b64decode(item["img"].split(",")[1]), np.uint8), 1)


class BoardTests(unittest.TestCase):
    def test_continuous_texture_and_targets(self):
        for key, (_, rects) in BOARDS.items():
            scene = load_scene(WEB / "scenes" / key)
            b = scene["board"]
            texture = image(b)
            self.assertEqual(len(scene["zones"]), len(rects))
            h, w = texture.shape[:2]
            head = np.array([0., 0., 105.])
            for z in scene["zones"]:
                x = (z["x"]-b["x"])/b["w"] + .5
                y = (b["y"]-z["y"])/b["h"] + .5
                dx, dy = z["w"]/b["w"]/2, z["h"]/b["h"]/2
                x1, y1, x2, y2 = round((x-dx)*w), round((y-dy)*h), round((x+dx)*w), round((y+dy)*h)
                self.assertEqual((x1, y1, x2, y2), rects[z["name"]])
                crop = texture[y1:y2,x1:x2]
                self.assertLess(np.mean(cv2.absdiff(crop, image(z))), 5)
                ray = np.array([z["x"], z["y"], z["d"]]) - head
                hit, _, target = hit_test_3d(head, ray, scene["zones"], tol_deg=0)
                self.assertEqual(hit["name"], z["name"])
                np.testing.assert_allclose(target, head+ray, atol=1e-6)
                # 같은 열의 상단 안내문과 포스터 밖 빈 공간을 구분한다.
                ray[1] = b["y"] + .45*b["h"]
                self.assertIsNone(hit_test_3d(head, ray, scene["zones"], tol_deg=0)[0])
            self.assertIsNone(hit_test_3d(head, -head, scene["zones"], tol_deg=0)[0])

    def test_unrelated_scene(self):
        scene = load_scene(WEB / "scenes" / "gallery.json")
        self.assertNotIn("board", scene)
        self.assertEqual(len(scene["zones"]), 4)


if __name__ == "__main__":
    unittest.main()
