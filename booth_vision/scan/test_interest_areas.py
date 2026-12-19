"""Run without a GPU, pretrained weights, user files or network."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import area_labels, area_tools, capture_views, interest_areas
else:
    import area_labels
    import area_tools
    import capture_views
    import interest_areas


class AreaTests(unittest.TestCase):
    def test_lasso_keeps_notch_and_rejects_bad_strokes(self):
        path = [[2, 2], [20, 2], [20, 10], [10, 10], [10, 20], [2, 20]]
        m = area_tools.lasso_mask(path, (24, 24))
        self.assertTrue(m[16, 6] and m[6, 16])
        self.assertFalse(m[16, 16] or m[0, 0])
        for bad in (None, path[:2], path*350, path+[[24, 1]], path+[[0, np.nan]],
                    [[1, 1], [2, 2], [3, 3]], path+[['x', 12]]):
            with self.assertRaises(ValueError):
                area_tools.lasso_mask(bad, (24, 24))

    def test_class_names(self):
        self.assertEqual(area_tools.categories_for_save(None, 4), [])
        self.assertEqual(area_tools.categories_for_save([" 작품 ", "작품"], 2), ["작품", "작품"])
        for values in ([], "12", [None, "B"], ["", "B"], ["x\ny", "B"], ["A"*31, "B"]):
            with self.assertRaises(ValueError):
                area_tools.categories_for_save(values, 2)

    def test_similar_is_local_and_excludes_self(self):
        items = [{"feature": np.array(v)} for v in [(1., 0.), (.8, .6), (0., 1.), (.96, .28)]] + [{}]
        self.assertEqual(area_tools.similar(items, 0), [3, 1])
        self.assertEqual(area_tools.similar(items, 4), [])

    def test_drag_rejects_leaks_and_isolated_details(self):
        image = np.zeros((100, 120, 3), np.uint8)
        cv2.rectangle(image, (30, 20), (90, 80), (255, 255, 255), -1)
        mask = image[:, :, 0] > 0
        self.assertTrue(area_tools.guides(image))
        self.assertEqual(len(area_tools.outlines(mask)), 1)
        leak, detail = np.ones_like(mask), np.zeros_like(mask)
        detail[40:50, 45:55] = True
        box = (24, 14, 96, 86)
        self.assertIsNone(area_tools.snap_mask([detail, leak], [1, 1], box))
        actual = area_tools.snap_mask([leak, mask, detail], [1, .9, 1], box)
        np.testing.assert_array_equal(mask, actual)

    def test_no_classifier_preserves_editable_regions(self):
        with patch.object(area_labels, "available", return_value=False):
            self.assertFalse(interest_areas.classify(None, [{}]))
        unknown = dict(category=area_labels.UNKNOWN, fraction=.2, quality=.9, bbox=(1, 1, 16, 16))
        background = dict(unknown, category=area_labels.BACKGROUND)
        self.assertEqual(interest_areas.select([unknown, dict(unknown), background]), [unknown])

    def test_group_only_close_matches(self):
        class Scan:
            @staticmethod
            def summarize(st, mask, poster):
                return {"w": 16, "h": 15, "x": 5, "y": 0, "d": 0}

        def item(x, name, d=0):
            mask = np.zeros((28, 60), bool)
            mask[3:20, x:x+8] = True
            return dict(x=x, y=0, d=d, w=8, h=15, mask=mask, category=name, bbox=(x, 3, 8, 17))

        items = [item(0, "식음료"), item(10, "식음료"), item(20, "상품"), item(30, "상품", 20)]
        merged = interest_areas.group_products(Scan, {}, items)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0]["members"], 2)
        self.assertFalse(merged[0]["mask"][:, 9].any())

    def test_retry_sparse_only_recovers_distinct_substantial_objects(self):
        def candidate(x, fraction):
            return dict(x=x, category="안내물", bbox=(x, 0, 15, 20), fraction=fraction, quality=.95)
        with patch.object(interest_areas, "_propose", side_effect=[
            ([candidate(0, .2)], True),
            ([candidate(1, .21), candidate(30, .05), candidate(60, .001)], True)
        ]):
            regions, _ = interest_areas.detect(None, {})
        self.assertEqual([v["x"] for v in regions], [0, 30])

    def test_views_keep_front_skip_duplicates_and_warn_on_flat_motion(self):
        rng = np.random.default_rng(1)
        source = rng.integers(20, 230, size=(288, 432), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "front.png", Path(root) / "side.png"
            Image.fromarray(source).save(a)
            Image.fromarray(np.roll(source, 8, axis=1)).save(b)
            photos, info = capture_views.select_views([a, a, b])
            self.assertEqual(photos, [a, b])
            self.assertEqual(info["used"], 2)
            self.assertIn("평면", info["advice"])
            frames, info = capture_views.select_views([b, b, b], video=True)
            self.assertEqual(frames, [b])
            self.assertEqual(info["reference"], 2)


if __name__ == "__main__":
    unittest.main()
