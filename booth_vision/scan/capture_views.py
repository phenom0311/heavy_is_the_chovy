"""Pick a sharp overview for a walk-by clip and reject redundant viewpoints."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _features(path):
    with Image.open(Path(path)) as img:
        gray = np.asarray(img.convert("L").resize((432, 288)))
    corners = cv2.goodFeaturesToTrack(gray, 350, .01, 7)
    return gray, corners, cv2.Laplacian(gray, cv2.CV_32F).var()


def _compare(a, b):
    """Return duplicate, support, and evidence of non-planar motion in the overlap."""
    image, points, _ = a
    target = b[0]
    same = cv2.absdiff(image, target).mean() < 2
    if same or points is None or len(points) < 16:
        return same, 0, False
    flow, status, _ = cv2.calcOpticalFlowPyrLK(image, target, points, None)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(target, image, flow, None)
    good = ((status & ok).ravel() != 0) & (np.linalg.norm(back-points, axis=2).ravel() < 1.2)
    p, q = points[good, 0], flow[good, 0]
    if len(p) < 16:
        return False, 0, False
    if np.median(np.linalg.norm(p-q, axis=1)) < 2.5 and good.mean() > .55:
        return True, len(p), False
    homography, inside = cv2.findHomography(p, q, cv2.RANSAC, 2.0)
    if homography is None or inside.sum() < 12:
        return False, 0, False
    predicted = cv2.perspectiveTransform(p[:, None], homography)[:, 0]
    residual = np.linalg.norm(predicted-q, axis=1)
    # A single homography also explains a flat wall or a rotating camera.
    # This is capture feedback only, not a metric baseline estimate.
    return False, int(inside.sum()), np.count_nonzero((residual > 2.5) & (residual < 25)) >= max(8, len(p)*.08)


def select_views(paths, video=False):
    paths = list(paths[:8])
    features = [_features(path) for path in paths]
    count = len(paths)
    middle = (count-1)/2
    # For a set of photos the operator deliberately puts the front image first.
    order = sorted(range(count), key=lambda i: abs(i-middle)) if video else list(range(count))
    kept = []
    for i in order:
        if any(_compare(features[j], features[i])[0] for j in kept):
            continue
        kept.append(i)
    support = {i: 0 for i in kept}
    parallax = False
    for k, i in enumerate(kept):
        for j in kept[k+1:]:
            _, matched, varied = _compare(features[i], features[j])
            support[i] += matched
            support[j] += matched
            parallax |= varied
    if video:
        sharp = max(float(f[2]) for f in features) or 1
        best = max(support.values()) or 1
        ref = max(kept, key=lambda i: .5*support[i]/best + .3*features[i][2]/sharp
                  - .2*abs(i-middle)/max(1, middle))
    else:
        ref = 0
    ordered = [ref, *(i for i in sorted(kept) if i != ref)]
    if len(kept) == 1:
        advice = "비슷한 화면이 반복돼 한 장으로 복원합니다. 다음에는 카메라를 옆으로 이동하세요."
    elif not max(support.values()):
        advice = "겹치는 특징이 적습니다. 같은 대상이 계속 보이게 천천히 움직이세요."
    elif not parallax:
        advice = "평면이거나 시점 차이가 작습니다. 실제 너비로 크기를 맞춰 주세요."
    else:
        advice = "여러 시점의 차이가 관측됐습니다. 기준 물체의 실제 너비를 확인하세요."
    return [paths[i] for i in ordered], {"sampled": count, "used": len(kept),
                                        "reference": ref+1, "advice": advice}
