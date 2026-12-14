"""Semi-automatic, class-aware areas of interest for the exhibition scanner."""
import logging
import math

import cv2
import numpy as np
import torch

if __package__:
    from . import area_labels as labels
else:
    import area_labels as labels


SMALL_ITEMS = {"상품", "식음료", "생활용품", "패션·잡화"}


def _crop(image, box, mask):
    x, y, w, h = box
    pad = max(3, int(.08 * max(w, h)))
    region = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
    # Retain some context, e.g. a drink on a shelf, without classifying the shelf instead.
    rgb = image[region].copy()
    outside = ~mask[region]
    rgb[outside] = rgb[outside] * .35 + 80
    return rgb


def classify(image, candidates):
    if not candidates or not labels.available():
        return False
    try:
        crops = [_crop(image, o["bbox"], o["mask"]) for o in candidates]
        predictions = labels.classifier().predict(crops)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        logging.warning("Area classifier unavailable (%s)", type(exc).__name__)
        return False
    for obj, (name, margin, vector, options) in zip(candidates, predictions, strict=True):
        obj["category"] = name
        obj["margin"] = margin
        obj["feature"] = vector
        obj["options"] = options
    return True


def overlap(a, b):
    """Intersection over smaller projected rectangle. SAM masks can be disjoint yet nested."""
    x, y, w, h = a
    u, v, s, t = b
    width = max(0, min(x+w, u+s) - max(x, u))
    height = max(0, min(y+h, v+t) - max(y, v))
    return width * height / max(1, min(w*h, s*t))


def select(candidates, limit=24):
    usable = [c for c in candidates if c["category"] != labels.BACKGROUND]
    for c in usable:
        # A large shelf can hide the products inside it. Prefer separate children
        # if several distinct packages or objects were detected on this fixture.
        kids = []
        if c["category"] in ("가구·시설", labels.UNKNOWN) or (c["category"] in SMALL_ITEMS and c["fraction"] > .18):
            for other in usable:
                box = other["bbox"]
                if (other["category"] in SMALL_ITEMS | {"화면·기기", "전시·장식", "식물"}
                        and .045*c["fraction"] <= other["fraction"] < .65*c["fraction"]
                        and overlap(c["bbox"], box) > .8 and all(overlap(box, k) < .35 for k in kids)):
                    kids.append(box)
        c["score"] = (c["quality"] + min(.56, 2.4*math.sqrt(c["fraction"])) +
                      min(.15, 3*c.get("margin", 0)) - .21*(c["category"] == labels.UNKNOWN)
                      - .22*(c["category"] == "가구·시설") - .8*(len(kids) >= 2))

    chosen = []
    for c in sorted(usable, key=lambda item: -item["score"]):
        if any(overlap(c["bbox"], other["bbox"]) > .50 for other in chosen):
            continue
        chosen.append(c)
        if len(chosen) == limit:
            break
    return sorted(chosen, key=lambda c: (round(c["bbox"][1]/50), c["bbox"][0]))


def group_products(scan, st, items):
    """Merge adjacent small products at similar depths. Never fill holes in the source mask."""
    groups = []
    for c in sorted(items, key=lambda o: o["x"]):
        if c["category"] in SMALL_ITEMS and c["w"] < 13:
            for row in groups:
                prev = row[-1]
                dx = c["x"] - prev["x"]
                if (prev["category"] == c["category"] and prev["w"] < 13 and
                        .2 < dx <= .85*(prev["w"]+c["w"]) and
                        abs(c["y"]-prev["y"]) < .42*max(c["h"], prev["h"]) and
                        abs(c["d"]-row[0]["d"]) < 10 and c["x"]-row[0]["x"] < 40):
                    row.append(c)
                    break
            else:
                groups.append([c])
        else:
            groups.append([c])
    result = []
    for row in groups:
        if len(row) == 1:
            result.extend(row)
            continue
        mask = np.logical_or.reduce([c["mask"] for c in row])
        box = cv2.boundingRect(mask.view(np.uint8))
        if any(overlap(box, other["bbox"]) > .45 for other in items
               if all(other is not item for item in row)):
            result.extend(row)
            continue
        size = scan.summarize(st, mask, poster=True)
        if size and size["w"] > max(c["w"] for c in row):
            merged = dict(row[0], mask=mask, bbox=box, **size, members=len(row), planar=True)
            if all("feature" in obj for obj in row):
                mean = np.mean([obj["feature"] for obj in row], axis=0)
                merged["feature"] = mean / max(np.linalg.norm(mean), 1e-8)
            result.append(merged)
        else:
            result.extend(row)
    return sorted(result, key=lambda c: (round(c["bbox"][1]/50), c["bbox"][0]))


def _propose(scan, st, frames, fine):
    image, valid = st["img"], st["valid"]
    height, width = valid.shape
    ox, oy = st["origin_px"]
    generator = scan.amg_obj() if fine else scan.amg()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                               enabled=scan.DEVICE == "cuda" and torch.cuda.is_bf16_supported()):
        masks = [*frames, *generator.generate(image)]
    candidates = []
    # Reject noise and empty background before sending bounded batches to CLIP.
    def priority(m):
        frac = np.count_nonzero(m["segmentation"]) / valid.size
        return float(m["predicted_iou"]) + min(.32, 1.6*math.sqrt(frac))
    for proposal in sorted(masks, key=priority, reverse=True):
        mask = proposal["segmentation"].astype(bool, copy=False)
        fraction = np.count_nonzero(mask) / mask.size
        if not (.0008 if fine else .0016) <= fraction <= .55 or mask[oy, ox]:
            continue
        box = cv2.boundingRect(mask.view(np.uint8))
        x, y, w, h = box
        if min(w, h) < 12 or fraction * mask.size < w*h*.23 or max(w/h, h/w) > 9:
            continue
        if not fine and (x <= 2 or y <= 2 or x+w >= width-2 or y+h >= height-2) and fraction < .035:
            continue
        if (w > .96*width and h > .65*height) or np.count_nonzero(valid & mask) < 40:
            continue
        if any(overlap(box, q["bbox"]) > .94 and
               min(q["fraction"], fraction) > .82*max(q["fraction"], fraction) for q in candidates):
            continue
        # Exclude mostly blank panels and the small slivers of background between items.
        window = np.s_[y:y+h, x:x+w]
        values = cv2.cvtColor(image[window], cv2.COLOR_RGB2GRAY)[mask[window]]
        if fraction < .04 and np.percentile(values, 95) - np.percentile(values, 5) < (22 if fine else 34):
            continue
        candidates.append(dict(mask=mask, bbox=box, quality=float(proposal["predicted_iou"]),
                               category=labels.UNKNOWN, fraction=fraction))
        if len(candidates) == 80:
            break

    classified = classify(image, candidates)
    measured = []
    for c in candidates:
        if c["category"] == labels.BACKGROUND:
            continue
        x, y, w, h = c["bbox"]
        if c["category"] == labels.UNKNOWN and ((x <= 2 or x+w >= width-2) and (y <= 2 or y+h >= height-2)):
            continue
        if c["quality"] > 1:  # A row of full printed panels outweighs a sub-image inside one.
            c["quality"] += .35
        # All targets use a vertical facing rectangle for the same hit_test_3d contract.
        # Avoid fitting a spurious steep plane to small rounded products.
        planar = c["category"] not in SMALL_ITEMS | {"전시·장식", "식물"}
        size = scan.summarize(st, c["mask"], poster=planar)
        if not size or not all(math.isfinite(size[k]) for k in ("x", "y", "d", "w", "h")):
            continue
        if min(size["w"], size["h"]) < 3 or max(size["w"], size["h"]) > 350:
            continue
        if max(abs(size["x"]), abs(size["y"]), abs(size["d"])) > 480:
            continue
        c.update(size)
        c["kind"] = "영역(자동)"
        c["planar"] = planar
        measured.append(c)
    if classified and not fine:
        measured = [o for o in measured if not (
            (o["category"] == labels.UNKNOWN and o["fraction"] < .014) or
            (o["category"] == "가구·시설" and o["fraction"] < .025))]
    return measured, classified


def detect(scan, st, frames=(), *, fine=False):
    proposals, classified = _propose(scan, st, frames, fine)
    result = select(proposals, limit=32 if fine else 40)
    if not fine:
        # A sparse coarse grid sometimes misses a large object between samples.
        # Retry only sparse scenes and keep substantial new regions, not tiny clutter.
        if len(result) <= 6 and sum(item["fraction"] >= .01 for item in result) < 3:
            extra, labelled = _propose(scan, st, (), True)
            classified |= labelled
            for item in select(extra):
                if item["fraction"] >= .015 and all(overlap(item["bbox"], o["bbox"]) <= .5 for o in result):
                    result.append(item)
        grouped = group_products(scan, st, result)
        best = sorted(grouped, key=lambda item: -item["score"])[:24]
        result = sorted(best, key=lambda c: (round(c["bbox"][1]/50), c["bbox"][0]))
    for i, item in enumerate(result, 1):
        item["name"] = f"영역 {i:02d}"
    return result, classified
