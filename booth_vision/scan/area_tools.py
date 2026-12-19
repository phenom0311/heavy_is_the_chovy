"""Image-space hints for the editor. Keep embeddings out of responses and scene files."""
import cv2
import numpy as np


def lasso_mask(points, shape):
    """Close a freehand stroke in image coordinates, preserving concavities."""
    if not isinstance(points, list) or not 3 <= len(points) <= 2048:
        raise ValueError("대상 둘레를 따라 올가미를 다시 그려 주세요.")
    h, w = shape
    if any(not isinstance(p, list) or len(p) != 2 or
           any(type(t) not in (int, float) for t in p) or
           not (0 <= p[0] < w and 0 <= p[1] < h) for p in points):
        raise ValueError("사진 범위 안에서 올가미를 그려 주세요.")
    path = np.rint(points).astype(np.int32).clip([0, 0], [w-1, h-1]).astype(np.int32)
    if cv2.contourArea(path) < 48:
        raise ValueError("조금 더 넓게 대상을 둘러싸 주세요.")
    return cv2.fillPoly(np.zeros(shape, np.uint8), [path], 1).astype(bool)


def categories_for_save(values, count):
    if values is None:
        return []
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("영역마다 분류 이름을 입력해 주세요.")
    names = []
    for text in values:
        if not isinstance(text, str) or not text.isprintable() or not 1 <= len(text.strip()) <= 30:
            raise ValueError("분류 이름은 1~30자로 입력해 주세요.")
        names.append(text.strip())
    return names


def similar(items, index):
    feature = items[index].get("feature")
    if feature is None:
        return []
    scores = [(float(feature @ obj["feature"]), j) for j, obj in enumerate(items)
              if j != index and obj.get("feature") is not None]
    return [j for score, j in sorted(scores, reverse=True) if score >= .80][:8]


def _path(contour):
    epsilon = max(1.5, cv2.arcLength(contour, True) / 350)
    return cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).tolist()


def outlines(mask):
    if mask is None:
        return []
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [_path(c) for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]
            if cv2.contourArea(c) > 16]


def guides(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 105)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    paths, boxes = [], []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < gray.size * .0008:
            break
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 14 or area > gray.size * .5 or area < .45*w*h:
            continue
        if any(max(abs(x-a), abs(y-b), abs(w-u), abs(h-v)) < 7 for a, b, u, v in boxes):
            continue
        paths.append(_path(c))
        boxes.append((x, y, w, h))
        if len(paths) == 80:
            break
    return paths


def snap_mask(masks, scores, box):
    """Choose a shape near the drag, declining small fragments and leaking masks."""
    x0, y0, x1, y1 = box
    area = (x1-x0)*(y1-y0)
    best, winner = 0, None
    for mask, score in zip(masks, scores):
        size = np.count_nonzero(mask)
        inside = np.count_nonzero(mask[y0:y1, x0:x1])
        if inside < .22*area or inside < .8*size or score < .55:
            continue
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        shared = max(0, min(x+w, x1)-max(x, x0)) * max(0, min(y+h, y1)-max(y, y0))
        iou = shared / max(1, area + w*h - shared)
        rank = iou + .4*float(score)
        if iou >= .45 and rank > best:
            winner, best = mask.astype(bool), rank
    return winner
