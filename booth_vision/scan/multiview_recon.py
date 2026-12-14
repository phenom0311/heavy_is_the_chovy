"""여러 장 사진 → 하나의 3D 점지도 (VGGT, Meta·Oxford, CVPR 2025 최우수 논문)

사진 한 장(MoGe-2)은 안 보이는 면·비스듬한 면의 깊이를 '추측'한다. 여러 각도에서 찍은 사진을 함께 넣으면
VGGT가 사진들의 촬영 위치를 스스로 맞추고(카메라 포즈 추정), 모든 사진의 점을 한 좌표계에 합친다.
  - 좌표계: 첫 번째(기준) 사진의 카메라 좌표 = OpenCV(x 오른쪽, y 아래, z 앞). 단일 사진 모드와 같다
  - 단위: VGGT는 상대 크기만 맞춘다 → 기준 사진에서 MoGe-2(미터 단위)와 비교해 실제 크기로 바꾼다(앱에서)
설치: install_vggt.bat (모델 약 5GB, C:\\dev\\Vision\\models\\hf 아래)
"""
from __future__ import annotations
import time
import numpy as np
import cv2
from PIL import Image
if __package__:
    from .scan_weights import cached_snapshot
else:
    from scan_weights import cached_snapshot

VGGT_ID = "facebook/VGGT-1B"
_vggt = None


def model(device, *, compact=False):
    global _vggt
    if _vggt is not None and _vggt[0] != (str(device), compact):
        unload()
    if _vggt is None:
        from vggt.models.vggt import VGGT
        folder = cached_snapshot(VGGT_ID, "config.json", "model.safetensors")
        net = VGGT.from_pretrained(str(folder) if folder else VGGT_ID)
        # Only camera poses and depth are used to unproject the scene.
        net.point_head = net.track_head = None
        if compact:
            import torch
            # Cast before the GPU transfer: the full FP32 backbone can itself
            # exhaust laptop VRAM. Pose and depth decoders stay in float32.
            net.aggregator.to(dtype=torch.bfloat16)
        _vggt = (str(device), compact), net.to(device).eval()
    return _vggt[1]


def unload():
    """Free the large multi-view model before loading depth, segmentation or gaze."""
    global _vggt
    _vggt = None
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _input_shape(height, width):
    """VGGT pad preprocessing rounds the short side to a multiple of the patch size."""
    scale = 518 / max(height, width)
    return round(height * scale / 14) * 14, round(width * scale / 14) * 14


def _ref_view(path, max_side):
    with Image.open(path) as image:
        img = np.array(image.convert("RGB"))
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def _compact_forward(net, images, progress):
    import torch
    batch = images.unsqueeze(0)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
        tokens, start = net.aggregator(batch.to(torch.bfloat16))
    # The camera consumes only the last layer. DPT consumes its own subset.
    keep = set(net.depth_head.intermediate_layer_idx) | {len(tokens) - 1}
    features = [x.float() if i in keep else None for i, x in enumerate(tokens)]
    del tokens
    progress("depth")
    pose = net.camera_head(features)[-1]
    depth, confidence = net.depth_head(features, images=batch, patch_start_idx=start, frames_chunk_size=1)
    return {"pose_enc": pose, "depth": depth, "depth_conf": confidence}


def _matches(rgb):
    """Mutual SIFT matches on the same visible pixels for every candidate."""
    sift = cv2.SIFT_create(nfeatures=1600)

    def nearest(a, b):
        return {(m.queryIdx, m.trainIdx) for m, n in cv2.BFMatcher().knnMatch(a, b, k=2)
                if m.distance < .72 * n.distance}

    ref, desc = sift.detectAndCompute(cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY), None)
    if len(ref) < 12:
        return []
    pairs = []
    for i, image in enumerate(rgb[1:], 1):
        pts, other = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        if len(pts) < 12:
            continue
        common = nearest(desc, other) & {(b, a) for a, b in nearest(other, desc)}
        if len(common) >= 12:
            a, b = zip(*[(ref[j].pt, pts[k].pt) for j, k in sorted(common)])
            pairs.append((i, np.float32(a), np.float32(b)))
    return pairs


def _alignment_error(world, projections, matches):
    """Median per-view reprojection residual in model pixels, including bad depths."""
    scores = []
    for i, src, dst in matches:
        points = cv2.remap(world[0], src[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
        p = projections[i]
        uvw = points @ p[:, :3].T + p[:, 3]
        good = np.isfinite(uvw).all(axis=1) & (uvw[:, 2] > 0)
        error = np.full(len(src), np.inf)
        uv = uvw[good, :2] / uvw[good, 2:]
        error[good] = np.linalg.norm(uv - dst[good], axis=1)
        scores.append(np.median(error))
    return float(np.median(scores)) if scores else np.inf


def _predict(net, images, compact, progress):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    pred = _compact_forward(net, images, progress) if compact else net(images)
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    depth = pred["depth"][0].float().cpu().numpy()
    conf = pred["depth_conf"][0].float().cpu().numpy()
    E, K = extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
    return unproject_depth_map_to_point_map(depth, E, K), conf, K @ E


def _unrotate(world, conf, projections, turns):
    """Return pixels, camera axes and projections to the original portrait frame."""
    world = np.rot90(world, -turns, axes=(1, 2))
    conf = np.rot90(conf, -turns, axes=(1, 2))
    h, w = world.shape[1:3]
    rotation = np.float32([[0, turns, 0], [-turns, 0, 0], [0, 0, 1]])
    pixels = rotation.T.copy()
    pixels[:2, 2] = [w-1, 0] if turns == 1 else [0, h-1]
    P = pixels @ projections
    P[:, :, :3] = P[:, :, :3] @ rotation
    return world @ rotation, conf, P


def run_vggt(paths, device="cpu", *, compact=False, progress=None):
    """Keep portrait and landscape pixels in the operator's original coordinates."""
    import torch
    from vggt.utils.load_fn import load_and_preprocess_images
    progress = progress or (lambda _: None)
    shapes = []
    for path in paths:
        with Image.open(path) as image:
            shapes.append(_input_shape(image.height, image.width))
    h, w = map(max, zip(*shapes))
    y, x = (518-h)//2, (518-w)//2
    padded = load_and_preprocess_images(paths, mode="pad")
    images = padded[:, :, y:y+h, x:x+w].contiguous()
    rgb = (images.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    portrait = h > w
    matches = _matches(rgb) if portrait and compact else []
    progress("model")
    with torch.inference_mode():
        net = model(device, compact=compact)
        progress("match")
        # The model expects a landscape or square input. On portrait footage
        # compare both rotations and an upright padded view against the same
        # observed matches. Without enough evidence keep the upright view.
        best = None
        for turns in ([1, -1, 0] if matches else [0]):
            if best is not None:
                progress("compare")
            batch = torch.rot90(images, turns, (2, 3)) if turns else (padded if portrait else images)
            try:
                world, conf, P = _predict(net, batch.contiguous().to(device), compact, progress)
            except torch.cuda.OutOfMemoryError:
                if best is None:
                    raise
                break
            if turns:
                world, conf, P = _unrotate(world, conf, P, turns)
            elif portrait:
                world, conf = world[:, :, x:x+w], conf[:, :, x:x+w]
                P[:, 0] -= x * P[:, 2]
            score = _alignment_error(world, P, matches)
            if best is None or score < best[0] or (not turns and score <= best[0] * 1.05):
                best = score, world, conf, turns
        score, world, conf, turns = best
        if matches:
            print(f"[scan] portrait alignment: {len(matches)} pairs, {turns} turns, median {score:.2f}px")
    progress("points")
    # Padded pixels are not observations, even when the network is confident.
    for i, (rh, rw) in enumerate(shapes):
        top, left = (h-rh)//2, (w-rw)//2
        conf[i, :top] = conf[i, top+rh:] = np.nan
        conf[i, :, :left] = conf[i, :, left+rw:] = np.nan
    return world, conf, rgb


def assemble(world, conf, rgb, ref_path, max_side=1280, keep=0.65, cloud_n=80000):
    """VGGT 결과 → 기준 사진 픽셀별 3D(pts) + 모든 사진 점(cloud)."""
    thr = np.nanquantile(conf, 1 - keep)                                      # 신뢰도 하위 35% 점 버림
    ok = (conf > thr) & np.isfinite(world).all(-1)
    cloud, crgb = world[ok], rgb[ok]
    if len(cloud) > cloud_n:
        idx = np.random.default_rng(0).choice(len(cloud), cloud_n, replace=False)
        cloud, crgb = cloud[idx], crgb[idx]
    img = _ref_view(ref_path, max_side)
    H, W = img.shape[:2]
    # 사진마다 크기가 다르면 VGGT가 흰 여백을 붙임 → 기준 사진 부분만 잘라냄
    with Image.open(ref_path) as original:
        rh, rw = _input_shape(original.height, original.width)
    Hm, Wm = world.shape[1:3]; top, left = (Hm - rh) // 2, (Wm - rw) // 2
    w_ref, ok_ref = world[0, top:top + rh, left:left + rw], ok[0, top:top + rh, left:left + rw]
    pts = cv2.resize(w_ref.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    valid = cv2.resize(ok_ref.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    pts[~valid] = np.nan
    return {"img": img, "pts": pts, "valid": valid & np.isfinite(pts).all(-1), "cloud": cloud, "cloud_rgb": crgb}


def reconstruct(paths, ref=0, device="cpu", max_side=1280, max_images=8, *, compact=False, progress=None):
    """paths: 사진 경로들, ref: 기준 사진(정면 카메라를 클릭할 사진) 번호(0부터)."""
    paths = list(paths)
    if not 0 <= ref < len(paths):
        raise ValueError(f"기준 사진 번호는 1~{len(paths)}")
    order = ([paths[ref]] + [p for i, p in enumerate(paths) if i != ref])[:max_images]   # 첫 사진의 카메라가 기준
    t0 = time.perf_counter()
    world, conf, rgb = run_vggt(order, device, compact=compact, progress=progress)
    r = assemble(world, conf, rgb, order[0], max_side)
    r.update(n=len(order), secs=time.perf_counter() - t0)
    return r


def metric_scale(pts_vggt, pts_metric, valid):
    """같은 기준 사진의 VGGT 점(상대 크기)과 MoGe 점(미터) → 곱할 배율. 카메라에서의 거리 비의 중앙값."""
    m = valid & np.isfinite(pts_metric).all(-1) & np.isfinite(pts_vggt).all(-1)
    a = np.linalg.norm(pts_metric[m], axis=1); b = np.linalg.norm(pts_vggt[m], axis=1)
    good = b > 1e-6
    if good.sum() < 100:
        return None
    return float(np.median(a[good] / b[good]))
