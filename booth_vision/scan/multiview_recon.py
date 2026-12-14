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


def model(device):
    global _vggt
    if _vggt is None:
        from vggt.models.vggt import VGGT
        folder = cached_snapshot(VGGT_ID, "config.json", "model.safetensors")
        net = VGGT.from_pretrained(str(folder) if folder else VGGT_ID)
        # Only camera poses and depth are used to unproject the scene.
        net.point_head = net.track_head = None
        _vggt = net.to(device).eval()
    return _vggt


def unload():
    """Free the large multi-view model before loading depth, segmentation or gaze."""
    global _vggt
    _vggt = None
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ref_view(path, max_side):
    """기준 사진을 VGGT 입력과 같은 영역으로 자른(세로가 길면 가운데) 고해상도 버전 → 클릭·분할용."""
    img = np.array(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    new_h = round(h * (518 / w) / 14) * 14
    if new_h > 518:                                     # VGGT 'crop' 모드와 같은 가운데 자르기
        keep = 518 / new_h; top = int(h * (1 - keep) / 2)
        img = img[top:top + int(h * keep)]
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def run_vggt(paths, device="cpu"):
    """VGGT 실행 → world(S,h,w,3, 첫 사진 카메라 좌표), conf(S,h,w), rgb(S,h,w,3)"""
    import torch
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    images = load_and_preprocess_images(paths).to(device)                  # (S,3,h,w), 가로 518
    with torch.no_grad():
        pred = model(device)(images)
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    depth = pred["depth"][0].float().cpu().numpy()                         # (S,h,w,1)
    conf = pred["depth_conf"][0].float().cpu().numpy()                     # (S,h,w)
    world = unproject_depth_map_to_point_map(depth, extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy())
    rgb = (images.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    return world, conf, rgb


def assemble(world, conf, rgb, ref_path, max_side=1280, keep=0.65, cloud_n=80000):
    """VGGT 결과 → 기준 사진 픽셀별 3D(pts) + 모든 사진 점(cloud)."""
    thr = np.quantile(conf, 1 - keep)                                      # 신뢰도 하위 35% 점 버림
    ok = (conf > thr) & np.isfinite(world).all(-1)
    cloud, crgb = world[ok], rgb[ok]
    if len(cloud) > cloud_n:
        idx = np.random.default_rng(0).choice(len(cloud), cloud_n, replace=False)
        cloud, crgb = cloud[idx], crgb[idx]
    img = _ref_view(ref_path, max_side)
    H, W = img.shape[:2]
    # 사진마다 크기가 다르면 VGGT가 흰 여백을 붙임 → 기준 사진 부분만 잘라냄
    w0, h0 = Image.open(ref_path).size
    rh = min(round(h0 * (518 / w0) / 14) * 14, 518); rw = 518
    Hm, Wm = world.shape[1:3]; top, left = (Hm - rh) // 2, (Wm - rw) // 2
    w_ref, ok_ref = world[0, top:top + rh, left:left + rw], ok[0, top:top + rh, left:left + rw]
    pts = cv2.resize(w_ref.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    valid = cv2.resize(ok_ref.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    pts[~valid] = np.nan
    return {"img": img, "pts": pts, "valid": valid & np.isfinite(pts).all(-1), "cloud": cloud, "cloud_rgb": crgb}


def reconstruct(paths, ref=0, device="cpu", max_side=1280, max_images=8):
    """paths: 사진 경로들, ref: 기준 사진(정면 카메라를 클릭할 사진) 번호(0부터)."""
    paths = list(paths)
    if not 0 <= ref < len(paths):
        raise ValueError(f"기준 사진 번호는 1~{len(paths)}")
    order = ([paths[ref]] + [p for i, p in enumerate(paths) if i != ref])[:max_images]   # 첫 사진의 카메라가 기준
    t0 = time.perf_counter()
    world, conf, rgb = run_vggt(order, device)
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
