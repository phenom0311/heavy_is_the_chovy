"""① 공간 스캔: 부스 전체 사진 한 장 → 3D 복원 → 영역 자동 제안/클릭 수정 → booth_layout.json

사용 모델 (2025 최신 오픈소스)
  - MoGe-2 (Microsoft, 2025): 단일 이미지에서 '미터 단위' 3D 점지도 + 카메라 내부값 + 법선을 한 번에 추정
  - SAM 2.1 (Meta): 클릭(점) 프롬프트 분할, 자동 마스크 제안
실행: python space_scan_app.py  →  브라우저에서 http://127.0.0.1:7860
"""
from __future__ import annotations
import json, os, tempfile, time
import numpy as np
import gradio as gr
import torch
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from geometry import fit_floor_plane, BoothFrame, summarize_object, summarize_poster
import cv2
if __package__:
    from .scan_weights import cached_snapshot
else:
    from scan_weights import cached_snapshot
LAYOUT_PATH = Path(__file__).resolve().parents[1] / "booth_layout.json"   # contracts/README.md 참고

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
# 속도는 사진 크기가 좌우함. vits나 낮은 MOGE_RES는 더 빠르지 않으면서 물체 크기가 달라지므로 기본으로 쓰지 않는다
_local_base = cached_snapshot("Ruicheng/moge-2-vitb-normal", "model.pt")
MOGE_ID = os.environ.get("MOGE_ID", "Ruicheng/moge-2-vitb-normal" if DEVICE == "cpu" or _local_base else "Ruicheng/moge-2-vitl-normal")
SAM_ID = os.environ.get("SAM_ID", "facebook/sam2.1-hiera-tiny")
MAX_SIDE = int(os.environ.get("SCAN_MAX_SIDE", "1280"))        # 사진 긴 변 상한(px)
MOGE_RES = int(os.environ.get("MOGE_RES", "9"))                # MoGe resolution_level (0~9)
AMG_POINTS = int(os.environ.get("AMG_POINTS", "24"))
COLORS = [(88, 166, 255), (63, 185, 80), (247, 120, 186), (210, 153, 34), (163, 113, 247), (57, 197, 207), (255, 123, 114), (227, 179, 65)]

_moge = _sam = _amg = _amg_obj = _font = None
AMG_OBJ_POINTS = int(os.environ.get("AMG_OBJ_POINTS", "40"))   # 작은 물건(병·제품)용: 점을 더 촘촘히


def release_scan_models():
    """Drop only the scan module's model references before starting VGGT."""
    import gc
    global _moge, _sam, _amg, _amg_obj
    _moge = _sam = _amg = _amg_obj = None
    gc.collect()


def moge(device=DEVICE):
    global _moge
    if _moge is None:
        try:
            from moge.model.v2 import MoGeModel
        except ImportError:                       # 구버전 설치 시 MoGe-1로 대체
            from moge.model.v1 import MoGeModel
        folder = cached_snapshot(MOGE_ID, "model.pt")
        source = folder / "model.pt" if folder else MOGE_ID
        try:
            _moge = MoGeModel.from_pretrained(source).eval()
        except OSError as exc:
            raise RuntimeError(f"깊이 모델 {MOGE_ID}의 model.pt를 읽지 못했습니다. "
                               "models/hf에 저장된 모델과 네트워크 연결을 확인하세요.") from exc
    return _moge.to(device)


def sam():
    global _sam
    if _sam is None:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from sam2.build_sam import HF_MODEL_ID_TO_FILENAMES, build_sam2
        config, weights = HF_MODEL_ID_TO_FILENAMES[SAM_ID]
        folder = cached_snapshot(SAM_ID, weights)
        if folder:
            _sam = SAM2ImagePredictor(build_sam2(config, str(folder / weights), device=DEVICE))
        else:
            _sam = SAM2ImagePredictor.from_pretrained(SAM_ID, device=DEVICE)
    return _sam


def amg():
    global _amg
    if _amg is None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        _amg = SAM2AutomaticMaskGenerator(sam().model, points_per_side=AMG_POINTS, points_per_batch=32, pred_iou_thresh=0.8,
                                          stability_score_thresh=0.9, min_mask_region_area=800)
    return _amg


def amg_obj():
    """작은 물건 찾기용 자동 분할: 촘촘한 점 + 작은 영역 허용."""
    global _amg_obj
    if _amg_obj is None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        _amg_obj = SAM2AutomaticMaskGenerator(sam().model, points_per_side=AMG_OBJ_POINTS, points_per_batch=32,
                                              pred_iou_thresh=0.75, stability_score_thresh=0.88, min_mask_region_area=60)
    return _amg_obj


# ------------------------------------------------------------------ 상태
def new_state():
    return {"img": None, "pts": None, "valid": None, "normal": None, "up": None,
            "origin_px": None, "frame": None, "yaw_adj": 0.0, "sam_ready": False, "scale": 1.0,
            "cloud": None, "cloud_rgb": None, "ends_px": {}, "zone_cfg": None, "centers_px": [],
            "prompts": [], "poly": [], "objects": [], "candidates": []}


def obj_points(st, mask):
    """마스크 안 3D 점(미터). 가장자리는 배경 깊이가 섞이기 쉬워 깎고, 깊이가 튀는 점은 버린다."""
    m = mask & st["valid"]
    k = max(3, int(np.sqrt(m.sum()) * 0.06)) | 1
    er = cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if er.sum() >= 50:
        m = er
    p = st["pts"][m]
    p = p[np.isfinite(p).all(1)]
    if len(p) < 20:
        return p
    r = np.linalg.norm(p, axis=1)                             # 사진 찍은 위치에서의 거리
    med = np.median(r); mad = np.median(np.abs(r - med)) + 1e-6
    return p[np.abs(r - med) < 3.0 * 1.4826 * mad + 0.02]


def summarize(st, mask, *, poster=False):
    p = obj_points(st, mask)
    if not len(p):
        return None
    inner = st["frame"].to_v(p)
    if poster:
        full = st["frame"].to_v(st["pts"][mask & st["valid"]])
        return summarize_poster(inner, full)
    return summarize_object(inner)


# ------------------------------------------------------------------ 위쪽(중력) 방향 찾기
def robust_up(points):
    """바닥이 보이면 바닥 법선, 벽·게시판만 찍혀 바닥이 없으면 '사진의 위쪽'을 벽 면에 맞춰 세운 방향.
    (벽 사진에서 게시판을 바닥으로 착각하면 배치도가 눕거나 대각선으로 나뉨 → 이를 막음)"""
    prior = np.array([0.0, -1.0, 0.0])                          # 휴대폰을 세워 찍으면 사진 위쪽 ≈ 하늘
    pts = points[np.isfinite(points).all(1)]
    floor = wall = None
    try:
        n, _ = fit_floor_plane(pts)
        if n @ prior > np.cos(np.radians(25)):
            floor = n
    except RuntimeError:
        pass
    try:                                                      # 카메라를 마주 보는 가장 큰 면 = 벽/게시판
        nw, _ = fit_floor_plane(pts, up_hint=(0.0, 0.0, -1.0))
        if abs(nw @ prior) < np.sin(np.radians(30)):
            wall = nw
    except RuntimeError:
        pass
    up = floor if floor is not None else prior
    how = "바닥 기준" if floor is not None else "사진 위쪽 기준(바닥 안 보임)"
    if wall is not None:                                      # 위쪽은 벽 면과 평행해야 함
        up = up - (up @ wall) * wall; how += " + 벽 면에 맞춤"
    return up / np.linalg.norm(up), how


# ------------------------------------------------------------------ 1. 3D 복원
def fit_size(img):
    scale = MAX_SIDE / max(img.shape[:2])
    if scale >= 1:
        return img
    import cv2
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def analyze(img, st, web=False, *, low_memory=False):
    if img is None:
        raise gr.Error("부스 전체 사진을 먼저 넣어주세요.")
    t0 = time.perf_counter()
    img = fit_size(img)
    st = new_state(); st["img"] = img
    device = "cpu" if low_memory else DEVICE
    t = torch.tensor(img / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
    out = moge(device).infer(t, resolution_level=MOGE_RES, use_fp16=(device == "cuda"))
    pts = out["points"].float().cpu().numpy()                     # (H,W,3) 미터, OpenCV 좌표
    valid = out["mask"].cpu().numpy().astype(bool) if "mask" in out else np.isfinite(pts).all(-1)
    st["pts"], st["valid"] = pts, valid & np.isfinite(pts).all(-1)
    st["normal"] = out["normal"].float().cpu().numpy() if "normal" in out else None
    st["up"], how = robust_up(pts[st["valid"]])
    msg = f"3D 복원 완료 · {time.perf_counter() - t0:.1f}초 · {img.shape[1]}x{img.shape[0]} · 장치 {device} · 모델 {MOGE_ID} · 위쪽: {how}\n다음: '정면 카메라 위치' 모드로 사진 속 정면 카메라를 클릭하세요."
    if web:
        return st, msg
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st)


# ------------------------------------------------------------------ 1-2. 여러 장으로 3D 복원 (VGGT)
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
VIDEO_FRAMES = int(os.environ.get("VIDEO_FRAMES", "8"))
_frame_cache = {}


def video_frames(path, n=VIDEO_FRAMES, *, directory=None):
    """영상 → 고르게 n장 뽑아 jpg로 저장(흔들린 장면은 피해서 주변에서 가장 선명한 것)."""
    if directory is None and path in _frame_cache:
        return _frame_cache[path]
    cap = cv2.VideoCapture(path); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise gr.Error(f"영상을 읽을 수 없습니다: {os.path.basename(path)}")
    out_dir = directory or tempfile.mkdtemp(prefix="scan_frames_")
    outs = []
    for i in range(n):
        best, best_s = None, -1
        c = int((i + 0.5) * total / n)
        for j in range(max(0, c - 6), min(total, c + 7), 3):  # 주변 몇 장 중 가장 선명한 것
            cap.set(cv2.CAP_PROP_POS_FRAMES, j); ok, fr = cap.read()
            if not ok: continue
            sharp = cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if sharp > best_s: best, best_s = fr, sharp
        if best is not None:
            p = os.path.join(out_dir, f"frame_{i + 1:02d}.jpg"); cv2.imwrite(p, best, [cv2.IMWRITE_JPEG_QUALITY, 95]); outs.append(p)
    cap.release()
    if directory is None:
        _frame_cache[path] = outs
    return outs


def file_paths(files):
    raw = [f if isinstance(f, str) else getattr(f, "name", f[0] if isinstance(f, (list, tuple)) else f) for f in (files or [])]
    out = []
    for p in raw:                                             # 영상은 고르게 뽑은 장면들로 바꿈
        out += video_frames(p) if str(p).lower().endswith(VIDEO_EXT) else [p]
    return out


def preview_files(files):
    ps = file_paths(files)
    return [(p, f"{i + 1}번") for i, p in enumerate(ps)]


@torch.inference_mode()
def analyze_multi(files, ref_no, st, web=False):
    paths = file_paths(files)
    if len(paths) < 2:
        raise gr.Error("사진을 2장 이상 넣어주세요. (정면 1장 + 좌우·대각선에서 3~5장 권장)")
    try:
        if __package__:
            from . import multiview_recon as MV
        else:
            import multiview_recon as MV
        try:
            r = MV.reconstruct(paths, int(ref_no) - 1, DEVICE, MAX_SIDE)
        finally:
            if web:
                MV.unload()
    except ImportError as e:
        raise gr.Error(f"VGGT가 설치되지 않았습니다. install_vggt.bat을 먼저 실행하세요. ({e})")
    except ValueError as e:
        raise gr.Error(str(e))
    return finish_multi(r, ref_no, web)


@torch.inference_mode()
def finish_multi(r, ref_no=1, web=False):
    """Apply metric scaling after the VGGT process has released its GPU memory."""
    if __package__:
        from .multiview_recon import metric_scale
    else:
        from multiview_recon import metric_scale
    st = new_state(); st["img"] = r["img"]
    # VGGT는 상대 크기 → 기준 사진을 MoGe-2(미터)로 한 번 더 보고 실제 크기로 맞춤
    t = torch.tensor(r["img"] / 255.0, dtype=torch.float32, device=DEVICE).permute(2, 0, 1)
    pm = moge().infer(t, resolution_level=MOGE_RES, use_fp16=(DEVICE == "cuda"))["points"].float().cpu().numpy()
    k = metric_scale(r["pts"], pm, r["valid"])
    note = f"실제 크기 배율 ×{k:.2f}(MoGe-2 기준)" if k else "실제 크기 맞춤 실패 → '크기 보정'에 줄자 값 하나 넣어주세요"
    if web and (not k or not np.isfinite(k) or k <= 0):
        raise ValueError("여러 시점의 실제 크기를 맞출 수 없습니다.")
    k = k or 1.0
    st["pts"], st["valid"] = r["pts"] * k, r["valid"]
    st["cloud"], st["cloud_rgb"] = r["cloud"] * k, r["cloud_rgb"]
    st["up"], how = robust_up(st["cloud"])                     # 모든 사진의 점으로 위쪽 방향을 찾음
    msg = (f"여러 장 3D 복원 완료 · 사진 {r['n']}장 · {r['secs']:.0f}초 · 점 {len(st['cloud']):,}개 · {note} · 위쪽: {how}\n"
           f"다음: 아래 사진(기준 {int(ref_no)}번)에서 '정면 카메라 위치'를 클릭하세요.")
    if web:
        return st, msg
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st)


# ------------------------------------------------------------------ 2. 클릭 처리
def on_click(mode, st, evt: gr.SelectData):
    if st["pts"] is None:
        raise gr.Error("먼저 '사진 분석'을 눌러주세요.")
    x, y = evt.index
    if mode == "구역 중심(물건) 찍기":
        if st["frame"] is None:
            raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
        st["centers_px"].append((x, y))
        msg = f"물건 {len(st['centers_px'])}개 찍음. 다 찍었으면 '찍은 물건 중심으로 나누기'를 누르세요."
        return st, render_overlay(st, preview=True), msg, gr.update(), gr.update(), gr.update()
    if mode in ("구역 왼쪽 위 모서리", "구역 오른쪽 아래 모서리"):
        if st["frame"] is None:
            raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
        st["ends_px"]["L" if mode == "구역 왼쪽 위 모서리" else "R"] = (x, y)
        msg = f"{mode} 지정. 두 모서리를 다 찍었으면 '가로로 나누기'를 누르세요(높이도 두 점으로 정해짐)."
        return st, render_overlay(st, preview=True), msg, gr.update(), gr.update(), gr.update()
    if mode == "정면 카메라 위치":
        st["origin_px"] = (x, y)
        rebuild_frame(st)
        msg = "원점 설정 완료. 이제 '자동 영역 제안'을 누르거나, '영역 그리기'/'+점'으로 물체를 직접 지정하세요."
    elif mode == "영역 그리기(꼭짓점)":
        st["poly"].append((x, y)); st["prompts"] = []
        msg = f"꼭짓점 {len(st['poly'])}개 · 영역 테두리를 따라 차례로 클릭하고 '물체 확정' (3개 이상)"
        return st, render_overlay(st, preview=True), msg, gr.update(), gr.update(), gr.update()
    else:
        st["poly"] = []
        st["prompts"].append((x, y, 1 if mode == "물체 +점" else 0))
        msg = f"점 {len(st['prompts'])}개 · 이름을 쓰고 '물체 확정'을 누르세요."
        return st, render_overlay(st, preview=True), msg, gr.update(), gr.update(), gr.update()   # 점만 찍을 때 3D 다시 그리지 않음
    return st, render_overlay(st, preview=True), msg, plot3d(st), plan(st), table(st)


def rebuild_frame(st):
    x, y = st["origin_px"]
    H, W = st["valid"].shape
    win = st["pts"][max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
    win = win[np.isfinite(win).all(1)]
    if len(win) == 0:
        raise gr.Error("그 지점의 깊이를 못 구했습니다. 조금 옆을 클릭해주세요.")
    st["frame"] = BoothFrame(np.median(win, 0), st["up"], yaw_adjust_deg=st["yaw_adj"])
    if st.get("zone_cfg") and st["objects"] and all(o.get("kind") == "구역" for o in st["objects"]):
        old = st["objects"]; new = make_zones(st, *st["zone_cfg"])   # 회전·크기 보정 후 구역을 다시 나눔
        for o, nw in zip(old, new):                           # 바꾼 이름·손으로 고친 값은 유지
            nw["name"] = o["name"]
            if "edits" in o: nw["edits"] = o["edits"]
        st["objects"] = new[:len(old)]
    for o in st["objects"]:
        if not str(o.get("kind", "")).startswith("구역"):
            poster = o.get("planar", str(o.get("kind", "")).startswith("포스터"))
            o.update(summarize(st, o["mask"], poster=poster) or {})
        o.update(o.get("edits", {}))                          # 표에서 손으로 고친 값은 유지


def preview_mask(st):
    if not st["prompts"]:
        return None
    if not st["sam_ready"]:                                   # 자동 제안만 쓰면 이 단계는 필요 없음
        sam().set_image(st["img"]); st["sam_ready"] = True
    p = np.array([[a, b] for a, b, _ in st["prompts"]], float)
    l = np.array([c for *_, c in st["prompts"]], int)
    masks, scores, _ = sam().predict(point_coords=p, point_labels=l, multimask_output=False)
    return masks[0].astype(bool)


def confirm_object(name, st):
    if st["frame"] is None:
        raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
    m = poly_mask(st) if len(st["poly"]) >= 3 else preview_mask(st)
    if m is None:
        raise gr.Error("'영역 그리기'로 꼭짓점 3개 이상을 찍거나, 물체 위를 '+점'으로 클릭해주세요.")
    add_object(st, name or f"영역{len(st['objects'])+1}", m)
    st["prompts"] = []; st["poly"] = []
    return st, render_overlay(st), "물체 추가됨", plot3d(st), plan(st), table(st)


def poly_mask(st):
    m = np.zeros(st["valid"].shape, np.uint8)
    cv2.fillPoly(m, [np.array(st["poly"], np.int32)], 1)
    return m.astype(bool)


def undo_point(st):
    if st["poly"]: st["poly"].pop()
    elif st["prompts"]: st["prompts"].pop()
    return st, render_overlay(st, preview=True), f"꼭짓점 {len(st['poly'])}개 · 점 {len(st['prompts'])}개"


def add_object(st, name, mask):
    s = summarize(st, mask)
    if s is None:
        raise gr.Error("이 영역은 깊이 값이 거의 없습니다. 조금 더 크게 잡아주세요.")
    st["objects"].append({"name": name, "mask": mask, **s})


def clear_prompts(st):
    st["prompts"] = []; st["poly"] = []; st["ends_px"] = {}; st["centers_px"] = []
    return st, render_overlay(st), "점 초기화"


# ------------------------------------------------------------------ 2-2. 가로로 구역 나누기 (A | B | C | D)
def _v_at(st, px):
    x, y = px
    win = st["pts"][max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
    win = win[np.isfinite(win).all(1)]
    return st["frame"].to_v(np.median(win, 0)) if len(win) else None


def make_zones(st, n_left, n_right, gap, y_lo, y_hi, d_tol=60.0):
    """부스 앞면을 좌우로 나눈다. 정면 카메라 자리(폭 gap)는 비우고 왼쪽 n_left칸, 오른쪽 n_right칸.
    범위: 두 모서리(왼쪽 위·오른쪽 아래)를 클릭했으면 그 사각형, 아니면 점지도에서 자동 + 높이 슬라이더."""
    fr = st["frame"]
    V = fr.to_v(st["pts"].reshape(-1, 3)).reshape(st["pts"].shape)
    ok = st["valid"] & np.isfinite(V).all(-1)
    ends = {k: _v_at(st, p) for k, p in st["ends_px"].items()}
    if ends.get("L") is not None and ends.get("R") is not None:
        y_lo, y_hi = sorted([float(ends["L"][1]), float(ends["R"][1])])
    band = ok & (np.abs(V[..., 2]) < d_tol) & (V[..., 1] > y_lo) & (V[..., 1] < y_hi)
    xs = V[..., 0][band]
    if len(xs) < 100 and len(ends) < 2:
        raise gr.Error("정면 카메라 주변(앞뒤 60cm, 지정한 높이)에 점이 거의 없습니다. 두 모서리를 클릭해 주세요.")
    x0 = ends["L"][0] if ends.get("L") is not None else float(np.percentile(xs, 3))
    x1 = ends["R"][0] if ends.get("R") is not None else float(np.percentile(xs, 97))
    if x1 < x0: x0, x1 = x1, x0
    dd = float(np.median(V[..., 2][band])) if band.any() else 0.0
    spans = []
    if n_left > 0 and x0 < -gap / 2:
        e = -gap / 2; wz = (e - x0) / n_left; spans += [(x0 + i * wz, x0 + (i + 1) * wz) for i in range(int(n_left))]
    if n_right > 0 and x1 > gap / 2:
        b0 = gap / 2; wz = (x1 - b0) / n_right; spans += [(b0 + i * wz, b0 + (i + 1) * wz) for i in range(int(n_right))]
    zones = []
    for i, (a, b) in enumerate(spans):
        mask = band & (V[..., 0] >= a) & (V[..., 0] < b)
        zones.append({"name": chr(ord("A") + i), "kind": "구역", "mask": mask, "x": (a + b) / 2, "y": (y_lo + y_hi) / 2,
                      "d": dd, "w": b - a, "h": float(y_hi - y_lo), "depth": 2 * d_tol, "n_points": int(mask.sum())})
    return zones


def align_to_wall(st, radius_m=1.5):
    """정면 카메라 주변 면(게시판·패널 벽)의 방향에 배치도를 맞춤 → 구역이 벽을 따라 똑바로 나뉨. 벽이 아니면 그대로."""
    O = st["frame"].O; up = st["frame"].up
    P = st["pts"][st["valid"]]; P = P[np.isfinite(P).all(1)]
    P = P[np.linalg.norm(P - O, axis=1) < radius_m]
    if len(P) < 500:
        return None
    P = P[np.random.default_rng(0).choice(len(P), min(20000, len(P)), replace=False)]
    try:
        n, _ = fit_floor_plane(P, up_hint=(0.0, 0.0, -1.0), thresh=0.02)
    except RuntimeError:
        return None
    if abs(n @ up) > np.sin(np.radians(25)):                  # 수평면이면(선반 위) 벽이 아님
        return None
    f0 = BoothFrame(O, up, yaw_adjust_deg=0).f
    ft = n - (n @ up) * up; ft /= np.linalg.norm(ft)
    if ft @ f0 < 0: ft = -ft
    ang = float(np.degrees(np.arctan2(up @ np.cross(f0, ft), f0 @ ft)))
    st["yaw_adj"] = round(ang, 1); rebuild_frame(st)
    return ang


def content_zones(k, wall, st, merge_gap=6.0, d_tol=60.0):
    """하드코딩 없이 '내용'으로 나누기: 사진 속 덩어리(포스터·제품·패널)를 AI로 찾고, 부스 앞면에 붙은 것만 남겨
    좌우 위치가 겹치는 것끼리 묶는다(위아래로 붙은 포스터는 한 구역). 정면 카메라 자리는 어느 구역에도 넣지 않는다.
    k=0이면 묶인 그대로, k>0이면 가장 가까운 묶음끼리 합치거나 넓은 묶음을 나눠서 k개로."""
    if st["frame"] is None:
        raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
    import time as _t
    t0 = _t.perf_counter()
    st["objects"] = []; st["zone_cfg"] = None
    ang = align_to_wall(st) if wall else None
    V = st["frame"].to_v(st["pts"].reshape(-1, 3)).reshape(st["pts"].shape)
    ok = st["valid"] & np.isfinite(V).all(-1)
    near = ok & (np.abs(V[..., 2]) < d_tol) & (np.abs(V[..., 1]) < 200)
    if near.sum() < 500:
        raise gr.Error("정면 카메라 주변에 점이 거의 없습니다.")
    span = np.percentile(V[..., 0][near], [2, 98]); span_w = span[1] - span[0]
    ox, oy = st["origin_px"]
    items = []
    for m in amg_obj().generate(st["img"]):
        mask = m["segmentation"].astype(bool); a = mask.mean()
        if not 0.001 <= a <= 0.3 or mask[oy, ox]:             # 너무 작거나 큼 / 정면 카메라 자체
            continue
        bx, by, bw, bh = m["bbox"]; Hh, Ww = mask.shape
        if bx <= 2 or by <= 2 or bx + bw >= Ww - 2 or by + bh >= Hh - 2:   # 사진 밖으로 잘린 것(벽 끝·유리창 등 배경)
            continue
        P = V[mask & near]
        if len(P) < 0.3 * mask.sum() or len(P) < 50:          # 부스 앞면에서 먼 것(창밖·반사·복도)
            continue
        x0, x1 = np.percentile(P[:, 0], [8, 92]); y0, y1 = np.percentile(P[:, 1], [8, 92])
        d0, d1 = np.percentile(P[:, 2], [10, 90])
        if (d1 - d0) > 20 and (d1 - d0) > 0.5 * (y1 - y0):   # 바닥·천장처럼 누운 면(깊이만 길게 변함)은 포스터가 아님
            continue
        if not -130 <= np.median(P[:, 1]) <= 130:             # 카메라 높이에서 너무 먼 것(바닥 타일·천장)
            continue
        if x1 - x0 > 0.55 * span_w or x1 - x0 < 3:            # 배경판 전체 같은 것 / 점
            continue
        items.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "mask": mask, "side": -1 if (x0 + x1) / 2 < 0 else 1})
    if not items:
        raise gr.Error("부스 앞면에서 덩어리를 찾지 못했습니다. '가로로 나누기'(균등)를 쓰거나 사진을 더 가까이 찍어주세요.")
    groups = []                                               # 좌우 겹침으로 묶기 (카메라 왼쪽/오른쪽은 따로)
    for it in sorted(items, key=lambda r: r["x0"]):
        g = groups[-1] if groups else None
        if g and g["side"] == it["side"] and it["x0"] <= g["x1"] + merge_gap:
            g["x1"] = max(g["x1"], it["x1"]); g["y0"] = min(g["y0"], it["y0"]); g["y1"] = max(g["y1"], it["y1"])
            g["mask"] = g["mask"] | it["mask"]; g["n"] += 1
        else:
            groups.append({**it, "n": 1})
    if k and k > 0:
        while len(groups) > k:                                # 가까운 이웃끼리 합치기(같은 쪽만, 안 되면 아무거나)
            gaps = [(groups[i + 1]["x0"] - groups[i]["x1"] + (0 if groups[i]["side"] == groups[i + 1]["side"] else 1e4), i)
                    for i in range(len(groups) - 1)]
            _, i = min(gaps); a_, b_ = groups[i], groups.pop(i + 1)
            a_.update(x1=max(a_["x1"], b_["x1"]), y0=min(a_["y0"], b_["y0"]), y1=max(a_["y1"], b_["y1"]), mask=a_["mask"] | b_["mask"], n=a_["n"] + b_["n"])
        while len(groups) < k:                                # 가장 넓은 묶음을 반으로
            i = max(range(len(groups)), key=lambda j: groups[j]["x1"] - groups[j]["x0"]); g = groups[i]
            mid = (g["x0"] + g["x1"]) / 2
            left = {**g, "x1": mid, "mask": g["mask"] & (V[..., 0] < mid)}; right = {**g, "x0": mid, "mask": g["mask"] & (V[..., 0] >= mid)}
            groups[i:i + 1] = [left, right]
    zones = []
    for i, g in enumerate(groups):                            # 같은 쪽 이웃과는 빈틈 가운데까지 넓혀 빈 곳이 없게
        lo, hi = g["x0"], g["x1"]
        if i > 0 and groups[i - 1]["side"] == g["side"]: lo = (groups[i - 1]["x1"] + g["x0"]) / 2
        if i + 1 < len(groups) and groups[i + 1]["side"] == g["side"]: hi = (g["x1"] + groups[i + 1]["x0"]) / 2
        P = V[g["mask"] & near]
        zones.append({"name": chr(ord("A") + i) if i < 26 else f"구역{i + 1}", "kind": "구역(내용)", "mask": g["mask"],
                      "x": (lo + hi) / 2, "y": (g["y0"] + g["y1"]) / 2, "d": float(np.median(P[:, 2])) if len(P) else 0.0,
                      "w": hi - lo, "h": g["y1"] - g["y0"] + 10, "depth": 10.0, "n_points": int(len(P))})
    st["objects"] = zones
    nl = sum(1 for z in zones if z["x"] < 0)
    msg = (f"내용 기반 구역 {len(zones)}개 (카메라 왼쪽 {nl} · 오른쪽 {len(zones) - nl}) · 덩어리 {len(items)}개를 묶음 · "
           f"{_t.perf_counter() - t0:.0f}초" + (f" · 벽 방향 {ang:+.1f}° 맞춤" if ang is not None else "") +
           "\n구역 수를 바꾸려면 '구역 수'를 정하고 다시 누르세요(0=내용대로). 표에서 이름을 바꾸세요.")
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st), gr.update(value=st["yaw_adj"])


def centered_zones(st, min_h=40.0):
    """찍은 물건마다 '그 물건이 가운데'인 구간을 만든다. 폭 = 양옆 이웃(다른 물건 또는 정면 카메라)까지 거리의 절반 중 작은 쪽 × 2
    → 모든 물건이 똑같이 자기 구간 한가운데에 오고(양 끝 포함), 카메라 자리는 어느 구간에도 들어가지 않는다."""
    V = st["frame"].to_v(st["pts"].reshape(-1, 3)).reshape(st["pts"].shape)
    ok = st["valid"] & np.isfinite(V).all(-1)
    cs = [(p, _v_at(st, p)) for p in st["centers_px"]]
    cs = sorted([(p, v) for p, v in cs if v is not None], key=lambda pv: pv[1][0])
    if not cs:
        raise gr.Error("'구역 중심(물건) 찍기'로 물건을 하나 이상 찍어주세요.")
    xs = [v[0] for _, v in cs]; marks = sorted(xs + [0.0])           # 0 = 정면 카메라
    zones = []
    for i, (p, v) in enumerate(cs):
        j = marks.index(v[0])
        gaps = [v[0] - marks[j - 1]] if j > 0 else []
        gaps += [marks[j + 1] - v[0]] if j + 1 < len(marks) else []
        half = min(gaps) / 2 if gaps else 30.0
        hh = min_h / 2
        mask = ok & (np.abs(V[..., 0] - v[0]) < half) & (np.abs(V[..., 1] - v[1]) < hh) & (np.abs(V[..., 2] - v[2]) < 40)
        zones.append({"name": chr(ord("A") + i), "kind": "구역(중심)", "mask": mask, "x": float(v[0]), "y": float(v[1]), "d": float(v[2]),
                      "w": 2 * half, "h": min_h, "depth": 20.0, "n_points": int(mask.sum())})
    return zones


def split_centered(wall, st):
    if st["frame"] is None:
        raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
    ang = align_to_wall(st) if wall else None
    st["zone_cfg"] = None
    st["objects"] = centered_zones(st)
    z = st["objects"]
    msg = (f"물건 중심 구간 {len(z)}개: " + ", ".join(f"{o['name']} 중심 X {o['x']:.0f}cm·폭 {o['w']:.0f}cm" for o in z)
           + (f" · 벽 방향 {ang:+.1f}° 맞춤" if ang is not None else ""))
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st), gr.update(value=st["yaw_adj"])


def split_zones(n_left, n_right, gap, y_lo, y_hi, wall, st):
    if st["frame"] is None:
        raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
    st["objects"] = []; st["zone_cfg"] = None
    ang = align_to_wall(st) if wall else None
    st["zone_cfg"] = (int(n_left), int(n_right), float(gap), float(y_lo), float(y_hi))
    st["objects"] = make_zones(st, *st["zone_cfg"])
    z = st["objects"]
    if not z:
        raise gr.Error("나눌 범위가 없습니다. 두 모서리를 클릭하거나 높이 범위를 넓혀주세요.")
    msg = (f"구역 {len(z)}개 (왼쪽 {int(n_left)} · 카메라 빈칸 {gap:.0f}cm · 오른쪽 {int(n_right)}): "
           f"X {z[0]['x'] - z[0]['w'] / 2:.0f} ~ {z[-1]['x'] + z[-1]['w'] / 2:.0f}cm, 높이 {z[0]['y'] - z[0]['h'] / 2:.0f}~{z[0]['y'] + z[0]['h'] / 2:.0f}cm"
           + (f" · 벽 방향에 맞춰 {ang:+.1f}° 회전" if ang is not None else "") + "\n표에서 이름을 제품명으로 바꾸세요.")
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st), gr.update(value=st["yaw_adj"])


# ------------------------------------------------------------------ 3. 자동 영역 제안
def auto_objects(st, max_n):
    """병·제품 같은 '작은 물건'을 찾는다. 유리·벽·바닥처럼 큰 면, 사진 가장자리에 잘린 것, 유리 반사(깊이가 이상함)는 뺀다.
    정면 카메라 자리(원점 15cm 안)는 카메라로 보고 제외. 왼쪽부터 A, B, C... 이름을 붙인다."""
    import time as _t
    t0 = _t.perf_counter()
    H, W = st["valid"].shape
    ms = amg_obj().generate(st["img"])
    cands, why = [], {"크기": 0, "가장자리": 0, "깊이": 0, "위치": 0, "겹침": 0, "카메라": 0}
    for m in sorted(ms, key=lambda r: -r["predicted_iou"]):
        mask = m["segmentation"].astype(bool); a = mask.mean()
        bx, by, bw, bh = m["bbox"]
        if not 0.0002 <= a <= 0.03 or mask.sum() / max(bw * bh, 1) < 0.35:
            why["크기"] += 1; continue
        if bx <= 2 or by <= 2 or bx + bw >= W - 2 or by + bh >= H - 2:
            why["가장자리"] += 1; continue
        if (mask & st["valid"]).sum() < 0.4 * mask.sum():
            why["깊이"] += 1; continue
        s_ = summarize(st, mask)
        if s_ is None or abs(s_["d"]) > 80 or abs(s_["y"]) > 120 or abs(s_["x"]) > 300 or not (3 <= s_["h"] <= 120 and 2 <= s_["w"] <= 80):
            why["위치"] += 1; continue
        if np.hypot(s_["x"], s_["d"]) < 15 and abs(s_["y"]) < 30:
            why["카메라"] += 1; continue
        dup = None
        for c in cands:
            inter = (mask & c["mask"]).sum()
            if inter > 0.3 * min(mask.sum(), c["mask"].sum()) or (abs(c["x"] - s_["x"]) < 8 and abs(c["d"] - s_["d"]) < 12):
                dup = c; break
        if dup is not None:                                   # 같은 물건의 일부(뚜껑·라벨) → 합치기
            dup["mask"] = dup["mask"] | mask; dup.update(summarize(st, dup["mask"]) or {}); why["겹침"] += 1; continue
        cands.append({"mask": mask, "kind": "물건", **s_})
    cands = sorted(cands, key=lambda c: c["x"])[:int(max_n)]
    for i, c in enumerate(cands):
        c["name"] = chr(ord("A") + i) if i < 26 else f"물건{i + 1}"
    return cands, f"물건 {len(cands)}개 찾음 ({_t.perf_counter() - t0:.0f}초, 후보 {len(ms)}개 중 제외: " + \
        ", ".join(f"{k} {v}" for k, v in why.items() if v) + ")"


def auto_propose(st, max_n, target="물건(병·제품)"):
    if st["frame"] is None:
        raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
    if target.startswith("물건"):
        st["objects"], info = auto_objects(st, max_n)
        msg = info + "\n이름이 왼쪽부터 A, B, C… 입니다. 틀린 것은 표에서 이름을 비우고, 빠진 것은 '+점'이나 '영역 그리기'로 추가하세요."
        return st, render_overlay(st), msg, plot3d(st), plan(st), table(st)
    H, W = st["valid"].shape
    ms = amg().generate(st["img"])
    fr = st["frame"]; cands = []
    for m in sorted(ms, key=lambda r: -r["area"]):
        mask = m["segmentation"].astype(bool)
        area = mask.mean()
        if area < 0.004 or area > 0.25:                       # 너무 작거나(잡음) 너무 큰(벽 전체) 영역 제외
            continue
        s = summarize(st, mask)
        if s is None or abs(s["d"]) > 250 or abs(s["x"]) > 400:  # 부스(정면 카메라 주변 ±4m) 밖 제외
            continue
        kind = "기타"
        if st["normal"] is not None:
            n = st["normal"][mask & st["valid"]].mean(0); n /= (np.linalg.norm(n) + 1e-9)
            if abs(n @ fr.up) > 0.8:
                kind = "가로면(테이블·진열대)"
            elif n @ fr.f > 0.5 or n @ fr.f < -0.5:
                kind = "세로면(패널·모니터·포스터)"
        if s["y"] < -150:                                     # 바닥
            continue
        if any((mask & c["mask"]).sum() / mask.sum() > 0.5 for c in cands):
            continue
        cands.append({"name": f"{kind} {len(cands)+1}", "mask": mask, "kind": kind, **s})
        if len(cands) >= int(max_n):
            break
    st["objects"] = cands
    msg = f"자동 제안 {len(cands)}개. 표에서 이름을 제품명으로 바꾸고, 필요 없는 줄은 이름을 비우세요. 마스크가 부족하면 '+점'으로 새로 지정하세요."
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st)


# ------------------------------------------------------------------ 4. 표에서 3D 수정
def apply_table(df, yaw_adj, st):
    rows = df.values.tolist() if hasattr(df, "values") else df
    before = table(st)
    keep = []
    for o, r, b in zip(st["objects"], rows, before):
        name = "" if r[0] is None else str(r[0]).strip()
        if not name or name == "nan":
            continue                                          # 이름을 비우면 삭제
        o["name"] = name
        for k, v, old in zip(["x", "y", "d", "w", "h"], r[1:6], b[1:6]):
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(v) and v != old:                   # 표 값은 반올림본이므로 바뀐 칸만 수정으로 본다
                o.setdefault("edits", {})[k] = v
                o[k] = v
        keep.append(o)
    st["objects"] = keep
    st["yaw_adj"] = float(yaw_adj)
    if st["origin_px"] is not None:
        rebuild_frame(st)
    return st, render_overlay(st), "수정 반영", plot3d(st), plan(st), table(st)


# ------------------------------------------------------------------ 5. 비스듬한 사진 보정: 정면 방향 자동 맞춤
def auto_align(st):
    """제품들이 한 줄(A B C D)로 놓였으면 그 줄을 X축으로, 하나뿐이면 그 판(패널)의 면 방향을 D축으로 맞춘다.
    사진을 비스듬히 찍어도 배치도가 '방문객이 정면에서 본 모습'이 되게 한다."""
    if st["frame"] is None or not st["objects"]:
        raise gr.Error("정면 카메라 위치와 물체를 먼저 지정해주세요.")
    up = st["frame"].up
    f0 = BoothFrame(st["frame"].O, up, yaw_adjust_deg=0).f
    hz = lambda v: (v - (v @ up) * up) / (np.linalg.norm(v - (v @ up) * up) + 1e-9)
    cs = [np.median(p, 0) for p in (obj_points(st, o["mask"]) for o in st["objects"] if "mask" in o) if len(p) >= 20]
    how = ""
    if len(cs) >= 2 and np.ptp([c @ np.cross(up, f0) for c in cs]) > 0.3:
        C = np.array(cs); C = C - C.mean(0)
        C = C - np.outer(C @ up, up)                           # 수평면에 투영
        line = np.linalg.svd(C, full_matrices=False)[2][0]     # 물체 중심들이 놓인 직선 방향
        ft = hz(np.cross(line, up)); how = f"물체 {len(cs)}개가 놓인 줄 기준"
    else:
        big = max((o for o in st["objects"] if "mask" in o), key=lambda o: o["mask"].sum())
        p = obj_points(st, big["mask"]); p = p - p.mean(0)
        ft = hz(np.linalg.svd(p, full_matrices=False)[2][-1]); how = f"'{big['name']}' 면 방향 기준"
    if ft @ f0 < 0:
        ft = -ft                                               # 방문객(사진 찍은 쪽)을 향하게
    ang = float(np.degrees(np.arctan2(up @ np.cross(f0, ft), f0 @ ft)))
    st["yaw_adj"] = round(ang, 1)
    rebuild_frame(st)
    return (st, render_overlay(st), f"정면 방향 자동 맞춤: {ang:+.1f}° 회전 ({how})", plot3d(st), plan(st), table(st),
            gr.update(value=st["yaw_adj"]))


# ------------------------------------------------------------------ 6. 줄자 한 번으로 크기(깊이) 보정
def scale_fix(a, b, real_cm, st):
    """단일 사진 깊이는 전체 배율이 틀리기 쉽다 → 줄자로 잰 실제 거리 하나로 전체 배율을 맞춘다."""
    if st["frame"] is None:
        raise gr.Error("정면 카메라 위치를 먼저 지정해주세요.")
    def pos(nm):
        nm = (nm or "").strip()
        if nm in ("", "정면 카메라", "카메라"):
            return np.zeros(3)
        for o in st["objects"]:
            if o["name"] == nm:
                return np.array([o["x"], o["y"], o["d"]])
        raise gr.Error(f"'{nm}' 이름의 물체가 없습니다(정면 카메라는 '정면 카메라').")
    meas = float(np.linalg.norm(pos(a) - pos(b)))
    if meas < 1 or not real_cm or real_cm <= 0:
        raise gr.Error("두 물체를 다르게 고르고 실제 거리(cm)를 넣어주세요.")
    k = float(real_cm) / meas
    st["pts"] = st["pts"] * k; st["scale"] *= k
    if st.get("cloud") is not None:
        st["cloud"] = st["cloud"] * k
    for o in st["objects"]:
        for key in list(o.get("edits", {})):                  # 손으로 고친 값도 같은 배율로
            o["edits"][key] *= k
    rebuild_frame(st)
    return st, render_overlay(st), f"크기 보정: 측정 {meas:.0f}cm → 실제 {real_cm:.0f}cm (×{k:.2f}, 누적 ×{st['scale']:.2f})", plot3d(st), plan(st), table(st)


def zones(objs, min_h=30.0):
    """작은 물건이 한 줄로 있으면 시선 판정 영역을 이웃과의 중간까지 넓힌다(병 폭 6cm로는 시선으로 맞히기 어려움)."""
    out = [dict(o) for o in objs]
    xs = sorted(o["x"] for o in out)
    for o in out:
        others = [x for x in xs if x != o["x"]]
        if not others:
            continue
        gap = min(abs(x - o["x"]) for x in others)
        o["obj_w"], o["obj_h"] = o["w"], o["h"]
        o["w"] = max(o["w"], 0.9 * gap); o["h"] = max(o["h"], min_h)
    return out


def export(st, widen=True):
    if not st["objects"]:
        raise gr.Error("저장할 물체가 없습니다.")
    names = [o["name"] for o in st["objects"]]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:                                                   # gaze가 이름을 키로 집계하므로 중복되면 합쳐짐
        raise gr.Error(f"이름이 겹칩니다: {', '.join(dup)}")
    data = {"units": "cm", "frame": "visitor: X=visitor right, Y=up, D=toward visitor; origin=front camera lens",
            "objects": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in o.items() if k in
                         ("name", "kind", "x", "y", "d", "w", "h", "depth", "obj_w", "obj_h")}
                        for o in (zones(st["objects"]) if widen else st["objects"])]}
    path = str(LAYOUT_PATH)   # gaze_tracker가 바로 읽는 위치
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    try:
        export_scene(st)                                      # 시선 뷰어용 3D 장면 + 구역 사진
        import web_scene                                      # 웹 화면(run_web.bat)이 자동으로 읽는 장면 파일
        web_scene.build(SCENE_DIR, data["objects"], WEB_SCENE, title="최근 스캔")
    except Exception as e:
        print("장면 저장 실패(배치도는 저장됨):", e)
    return path


SCENE_DIR = LAYOUT_PATH.parent / "runtime" / "scene"
WEB_SCENE = LAYOUT_PATH.parents[1] / "web_demo" / "scene" / "booth_scene.json"


def export_scene(st, n=40000):
    """시선 뷰어(viewer/gaze_viewer.py)가 쓰는 파일: points.npz(부스 좌표 점지도), zones.json + zone_N.jpg(구역 사진)."""
    import cv2 as _cv2
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    fr = st["frame"]
    if st.get("cloud") is not None:
        P, C = st["cloud"], st["cloud_rgb"]
    else:
        m = st["valid"]; P, C = st["pts"][m], st["img"][m]
    idx = np.random.default_rng(0).choice(len(P), min(n, len(P)), replace=False)
    V = fr.to_v(P[idx]); C = C[idx]
    keep = np.isfinite(V).all(1) & (np.abs(V).max(1) < 600)
    np.savez_compressed(SCENE_DIR / "points.npz", v=V[keep].astype(np.float16), rgb=C[keep].astype(np.uint8))
    zones = []
    H, W = st["img"].shape[:2]
    for i, o in enumerate(st["objects"]):
        ys, xs = np.nonzero(o["mask"]) if "mask" in o else ([], [])
        fn = None
        if len(xs):
            x0, x1 = np.percentile(xs, [1, 99]).astype(int); y0, y1 = np.percentile(ys, [1, 99]).astype(int)
            px, py = int((x1 - x0) * 0.08) + 4, int((y1 - y0) * 0.08) + 4
            crop = st["img"][max(0, y0 - py):min(H, y1 + py), max(0, x0 - px):min(W, x1 + px)]
            fn = f"zone_{i}.jpg"; _cv2.imwrite(str(SCENE_DIR / fn), _cv2.cvtColor(crop, _cv2.COLOR_RGB2BGR), [_cv2.IMWRITE_JPEG_QUALITY, 92])
        zones.append({"name": o["name"], "image": fn, "color": COLORS[i % len(COLORS)]})
    full = "scene_full.jpg"; _cv2.imwrite(str(SCENE_DIR / full), _cv2.cvtColor(render_overlay(st), _cv2.COLOR_RGB2BGR), [_cv2.IMWRITE_JPEG_QUALITY, 88])
    (SCENE_DIR / "zones.json").write_text(json.dumps({"zones": zones, "overview": full}, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ 시각화
def label_font(size=20):
    global _font
    if _font is None:
        path = font_manager.findfont(font_manager.FontProperties(family=plt.rcParams["font.family"]))
        _font = ImageFont.truetype(path, size)
    return _font


def render_overlay(st, preview=False):
    img = st["img"].copy().astype(np.float32)
    for i, o in enumerate(st["objects"]):
        c = np.array(COLORS[i % len(COLORS)], np.float32)
        img[o["mask"]] = img[o["mask"]] * 0.45 + c * 0.55
    if preview and st["prompts"]:
        m = preview_mask(st)
        if m is not None:
            img[m] = img[m] * 0.4 + np.array([255, 255, 255], np.float32) * 0.6
    img = img.clip(0, 255).astype(np.uint8)
    import cv2
    if st["objects"]:                                         # cv2.putText는 한글을 못 그림
        pil = Image.fromarray(img); draw = ImageDraw.Draw(pil); font = label_font()
        for idx, o in enumerate(st["objects"], 1):
            ys, xs = np.nonzero(o["mask"])
            caption = f"{idx:02d}" if o.get("category") else o["name"]
            draw.text((int(xs.mean()), int(ys.mean())), caption, font=font, fill=(255, 255, 255), anchor="mm",
                      stroke_width=2, stroke_fill=(0, 0, 0))
        img = np.array(pil)
    if st["poly"]:
        P = np.array(st["poly"], np.int32)
        if len(P) >= 3:
            ov = img.copy(); cv2.fillPoly(ov, [P], (255, 255, 255)); img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        cv2.polylines(img, [P], len(P) >= 3, (255, 255, 0), 2)
        for q in P: cv2.circle(img, tuple(int(v) for v in q), 6, (255, 255, 0), -1)
    for cx_, cy_ in st.get("centers_px", []):
        cv2.drawMarker(img, (int(cx_), int(cy_)), (0, 255, 255), cv2.MARKER_CROSS, 26, 3)
    for k, (ex, ey) in st.get("ends_px", {}).items():
        cv2.drawMarker(img, (int(ex), int(ey)), (255, 80, 0), cv2.MARKER_TILTED_CROSS, 28, 3)
    for x, y, l in st["prompts"]:
        cv2.circle(img, (int(x), int(y)), 9, (0, 255, 0) if l else (255, 0, 0), -1)
    if st["origin_px"]:
        cv2.drawMarker(img, st["origin_px"], (255, 255, 0), cv2.MARKER_STAR, 34, 3)
    return img


def plot3d(st, n=12000):
    fig = go.Figure()
    if st["pts"] is not None and st["frame"] is not None:
        if st.get("cloud") is not None:                       # 여러 장 모드: 모든 사진의 점
            idx = np.random.default_rng(0).choice(len(st["cloud"]), min(2 * n, len(st["cloud"])), replace=False)
            P = st["frame"].to_v(st["cloud"][idx]); C = st["cloud_rgb"][idx]
            near = np.abs(P).max(1) < 600                     # 부스 주변 6m만(창밖·복도 끝 제외)
            P, C = P[near], C[near]
        else:
            idx = np.flatnonzero(st["valid"].ravel())
            idx = np.random.default_rng(0).choice(idx, min(n, len(idx)), replace=False)
            P = st["frame"].to_v(st["pts"].reshape(-1, 3)[idx]); C = st["img"].reshape(-1, 3)[idx]
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 2], z=P[:, 1], mode="markers",
                                   marker=dict(size=1.5, color=[f"rgb({r},{g},{b})" for r, g, b in C]), name="점지도"))
        for i, o in enumerate(st["objects"]):
            r, g, b = COLORS[i % len(COLORS)]
            fig.add_trace(go.Scatter3d(x=[o["x"]], y=[o["d"]], z=[o["y"]], mode="markers+text", text=[o["name"]],
                                       marker=dict(size=9, color=f"rgb({r},{g},{b})"), name=o["name"]))
        fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", text=["정면 카메라"],
                                   marker=dict(size=8, color="white", symbol="diamond"), name="카메라"))
    fig.update_layout(scene=dict(xaxis_title="X 방문객 오른쪽(cm)", yaxis_title="D 방문객 쪽(cm)", zaxis_title="Y 위(cm)",
                                 aspectmode="data", bgcolor="#0d1117", yaxis=dict(autorange="reversed"),   # 뒤집어야 사진과 좌우가 같음
                                 camera=dict(eye=dict(x=0.3, y=-1.4, z=0.6))), paper_bgcolor="#0d1117",
                      font_color="#e6edf3", height=520, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def plan(st):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=110)
    ax.set_facecolor("#0d1117"); fig.patch.set_facecolor("#0d1117")
    ax.tick_params(colors="#8b949e"); [s.set_color("#30363d") for s in ax.spines.values()]
    ax.set_xlabel("X: 방문객 오른쪽 (cm)", color="#e6edf3"); ax.set_ylabel("D: 방문객 쪽 거리 (cm)", color="#e6edf3")
    ax.axhline(0, color="#30363d"); ax.plot([0], [0], marker="*", ms=16, color="#ffd33d")
    ax.text(0, -18, "정면 카메라", color="#ffd33d", ha="center")
    for i, o in enumerate(st["objects"]):
        c = np.array(COLORS[i % len(COLORS)]) / 255
        ax.add_patch(plt.Rectangle((o["x"] - o["w"] / 2, o["d"] - max(o["depth"], 6) / 2), max(o["w"], 10), max(o["depth"], 6),
                                   color=c, alpha=0.6))
        ax.text(o["x"], o["d"] + 12, f"{o['name']}\n(Y {o['y']:.0f})", color="white", ha="center", fontsize=8)
    ax.set_xlim(-250, 250); ax.set_ylim(-120, 300); ax.set_aspect("equal"); ax.grid(color="#21262d")
    ax.set_title("위에서 본 부스 배치도", color="#e6edf3")
    plt.close(fig)                                            # 클릭마다 새로 그리므로 닫아서 메모리 누적 방지
    return fig


def table(st):
    return [[o["name"], round(o["x"]), round(o["y"]), round(o["d"]), round(o["w"]), round(o["h"])] for o in st["objects"]]


# ------------------------------------------------------------------ UI
with gr.Blocks(title="부스 공간 스캔") as demo:
    gr.Markdown("## ① 부스 공간 스캔 — 사진 한 장으로 3D 배치도 만들기\n"
                "1) 멀리서 부스 전체(정면 카메라 포함)를 찍은 사진을 넣고 **사진 분석** → 2) 모드 '정면 카메라 위치'로 사진 속 카메라 클릭 → "
                "3) **자동 영역 제안**, 또는 '영역 그리기'(꼭짓점 클릭)·'+점/−점' 후 **물체 확정** → "
                "4) 비스듬히 찍었으면 **정면 방향 자동 맞춤**, 줄자로 거리 하나 재서 **크기 보정** → 5) 표에서 이름·좌표 수정 후 **표 수정 반영** → 6) **배치 저장**")
    st = gr.State(new_state())
    with gr.Row():
        with gr.Column(scale=3):
            with gr.Tab("사진 여러 장 (정확, 권장)"):
                mfiles = gr.File(label="같은 부스를 여러 각도에서 찍은 사진 2~8장, 또는 영상 1개(부스 앞을 천천히 좌→우로 걸으며 10초)", file_count="multiple", file_types=["image", "video"], type="filepath")
                mgal = gr.Gallery(label="넣은 사진 (번호 확인)", columns=6, height=150, interactive=False)
                with gr.Row():
                    mref = gr.Number(label="기준 사진 번호 (정면 카메라를 클릭할 사진, 정면에서 찍은 것)", value=1, precision=0)
                    mbtn = gr.Button("여러 장으로 3D 복원 (VGGT)", variant="primary")
                gr.Markdown("정면 1장 + 왼쪽·오른쪽 대각선, 조금 높은 곳에서 3~5장. 모든 사진에 같은 물체들이 겹쳐 보이게. CPU는 1~3분 걸림")
            with gr.Tab("사진 한 장 (빠름)"):
                inp = gr.Image(label="부스 전체 사진", type="numpy")
                btn = gr.Button("사진 분석 (3D 복원)", variant="primary")
            view = gr.Image(label="여기를 클릭해서 지정", type="numpy", interactive=False)
            mode = gr.Radio(["정면 카메라 위치", "구역 중심(물건) 찍기", "구역 왼쪽 위 모서리", "구역 오른쪽 아래 모서리", "영역 그리기(꼭짓점)", "물체 +점", "물체 −점"], value="정면 카메라 위치", label="클릭 모드",
                            info="영역 그리기: 원하는 영역 테두리를 따라 꼭짓점을 차례로 클릭(올가미). +점/−점: AI가 경계를 찾아줌")
            with gr.Row():
                name = gr.Textbox(label="물체 이름", placeholder="예: GPUBASE 패널")
                conf = gr.Button("물체 확정"); und = gr.Button("마지막 점 취소"); clr = gr.Button("점 초기화")
            with gr.Group():
                gr.Markdown("**가로로 구역 나누기** — 정면 카메라 자리는 비우고 왼쪽 n칸 | 카메라 | 오른쪽 m칸. "
                            "범위는 '구역 왼쪽 위 모서리'·'구역 오른쪽 아래 모서리'를 클릭(권장)하거나 자동")
                with gr.Row():
                    znl = gr.Slider(0, 6, value=2, step=1, label="카메라 왼쪽 구역 수")
                    znr = gr.Slider(0, 6, value=2, step=1, label="카메라 오른쪽 구역 수")
                    zgap = gr.Slider(0, 80, value=20, step=5, label="카메라 빈칸 폭(cm)")
                with gr.Row():
                    zlo = gr.Slider(-150, 50, value=-30, step=5, label="아래 끝(cm, 모서리 안 찍었을 때)")
                    zhi = gr.Slider(0, 250, value=80, step=5, label="위 끝(cm)")
                    zwall = gr.Checkbox(value=True, label="벽·게시판 면에 맞춰 자동 정렬")
                    zbtn = gr.Button("가로로 나누기(균등)")
            with gr.Group():
                gr.Markdown("**물건 중심 구간** — '구역 중심(물건) 찍기'로 물건마다 한 번씩 클릭 → 각 물건이 자기 구간 한가운데(양 끝도 공평), 카메라 자리는 제외")
                xbtn = gr.Button("찍은 물건 중심으로 나누기", variant="primary")
            with gr.Group():
                gr.Markdown("**내용 기반 자동 구역 (권장)** — 포스터·제품 덩어리를 AI가 찾아 좌우 위치로 묶음. 카메라 자리는 자동 제외")
                with gr.Row():
                    ck = gr.Slider(0, 8, value=0, step=1, label="구역 수 (0 = 내용대로 자동)")
                    cbtn = gr.Button("내용 기반 자동 구역", variant="primary")
            with gr.Row():
                ptarget = gr.Radio(["물건(병·제품)", "면(패널·포스터·벽)"], value="물건(병·제품)", label="자동으로 찾을 것")
                nprop = gr.Slider(2, 12, value=8, step=1, label="최대 개수")
                auto = gr.Button("자동 영역 제안", variant="primary")
            msg = gr.Textbox(label="안내", lines=2)
            with gr.Accordion("정확도 보정 (비스듬한 사진·깊이)", open=True):
                with gr.Row():
                    align = gr.Button("정면 방향 자동 맞춤")
                    gr.Markdown("사진을 비스듬히 찍었을 때: 물체들이 놓인 줄(또는 패널 면)을 기준으로 배치도를 정면으로 돌림")
                with gr.Row():
                    sa = gr.Textbox(label="기준 1", value="정면 카메라"); sb = gr.Textbox(label="기준 2", placeholder="예: A")
                    sreal = gr.Number(label="줄자로 잰 실제 거리(cm)"); sbtn = gr.Button("크기 보정")
        with gr.Column(scale=3):
            p3 = gr.Plot(label="3D 점지도 (드래그로 회전)")
            pl = gr.Plot(label="배치도")
    with gr.Row():
        tbl = gr.Dataframe(headers=["이름", "X(cm)", "Y(cm)", "D(cm)", "폭", "높이"], datatype=["str", "number", "number", "number", "number", "number"],
                           interactive=True, label="영역 목록 — 숫자를 고치면 3D 위치가 수정됩니다. 이름을 비우면 삭제.", col_count=(6, "fixed"))
    with gr.Row():
        yaw = gr.Slider(-90, 90, value=0, step=0.5, label="정면 방향 회전(°) — '정면 방향 자동 맞춤'이 채워줌. 비뚤면 손으로 조정 후 '표 수정 반영'")
        app = gr.Button("표 수정 반영")
        widen = gr.Checkbox(value=True, label="저장할 때 시선 영역을 이웃 물건과의 중간까지 넓히기(작은 물건 권장)")
        exp = gr.Button("배치 저장 (booth_layout.json)", variant="primary"); fout = gr.File(label="저장 파일")

    outs = [st, view, msg, p3, pl, tbl]
    btn.click(analyze, [inp, st], outs)
    mfiles.change(preview_files, [mfiles], [mgal])
    mbtn.click(analyze_multi, [mfiles, mref, st], outs)
    view.select(on_click, [mode, st], outs)
    conf.click(confirm_object, [name, st], outs)
    clr.click(clear_prompts, [st], [st, view, msg])
    und.click(undo_point, [st], [st, view, msg])
    align.click(auto_align, [st], outs + [yaw])
    sbtn.click(scale_fix, [sa, sb, sreal, st], outs)
    auto.click(auto_propose, [st, nprop, ptarget], outs)
    xbtn.click(split_centered, [zwall, st], outs + [yaw])
    cbtn.click(content_zones, [ck, zwall, st], outs + [yaw])
    zbtn.click(split_zones, [znl, znr, zgap, zlo, zhi, zwall, st], outs + [yaw])
    app.click(apply_table, [tbl, yaw, st], outs)
    exp.click(export, [st, widen], [fout])

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(LAYOUT_PATH)])             # 저장 파일이 실행 폴더 밖에 있어도 내려받기 칸에 표시
