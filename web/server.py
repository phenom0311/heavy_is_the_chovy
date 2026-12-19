"""EyeView (아이뷰) — 통합 전시 공간 3D 스캔 & 실시간 다인원 시선 분석 서버

실행: run_app.bat  →  http://127.0.0.1:8000
  /                 통합 웹 앱 (공간 스캔 · 실시간 3D 시선 뷰어 · 전시 통계 리포트)
  /api/scan/*       MoGe-2 / VGGT 3D 복원 + SAM 2.1 영역 분할·CLIP 분류 + 저장
  /api/gaze/*       GPU L2CS-Net 다인원·다중카메라 실시간 시선 추적 · 보정 · 영상 분석
  /ws/gaze          실시간 다인원 3D 상태 + 프리뷰 스트리밍 WebSocket
  /scenes/*         저장된 3D 부스 장면(JSON + 포인트 클라우드 + 포스터 썸네일)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
import uvicorn

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
SCENES = WEB / "scenes"
SAMPLES = WEB / "samples"
SCENES.mkdir(exist_ok=True)
SAMPLES.mkdir(exist_ok=True)

for p in (ROOT / "booth_vision" / "scan", ROOT / "booth_vision" / "common", ROOT / "booth_vision" / "gaze"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import web_scene
import area_labels
import area_tools
from capture_views import select_views
import interest_areas
import multiview_worker as multiview
from board_scene import load_scene

_A = None
_GAZE = None


def A():
    """공간 스캔 모듈 지연 로드 (MoGe-2 / SAM 2.1 / VGGT)."""
    global _A
    if _A is None:
        import space_scan_app as m
        _A = m
    return _A


def G():
    """다인원 시선 추적 서비스 지연 로드."""
    global _GAZE
    if _GAZE is None:
        from engine import GazeService
        _GAZE = GazeService()
    return _GAZE


S: dict[str, Any] = {"st": None}
app = FastAPI(title="EyeView · 부스 시선 레이더")


def jpeg_url(arr: np.ndarray, q: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def err(e: Exception):
    raise HTTPException(400, str(getattr(e, "message", None) or e))


def zone_list(st: dict) -> list[dict]:
    out = []
    for i, o in enumerate(st["objects"]):
        ys, xs = np.nonzero(o["mask"]) if "mask" in o else ([], [])
        box = (
            [int(np.percentile(xs, 2)), int(np.percentile(ys, 2)), int(np.percentile(xs, 98)), int(np.percentile(ys, 98))]
            if len(xs)
            else None
        )
        c = A().COLORS[i % len(A().COLORS)]
        out.append({
            "i": i,
            "name": o["name"],
            "kind": o.get("kind", "영역"),
            "category": o.get("category", "안내물" if o.get("kind", "").startswith("포스터") else area_labels.UNKNOWN),
            "members": o.get("members", 1),
            "options": o.get("options", []),
            "outline": area_tools.outlines(o.get("mask")),
            "similar": area_tools.similar(st["objects"], i),
            "x": round(float(o["x"]), 1),
            "y": round(float(o["y"]), 1),
            "d": round(float(o["d"]), 1),
            "w": round(float(o["w"]), 1),
            "h": round(float(o["h"]), 1),
            "yaw": round(float(o.get("yaw", 0.0)), 1),
            "side": "left" if o["x"] < 0 else "right",
            "color": "#%02x%02x%02x" % tuple(c),
            "box": box,
        })
    return out


def cloud(st: dict, n: int = 80000) -> dict | None:
    """3D 포인트 클라우드 (카메라 좌표 m: x 오른쪽, y 아래, z 앞)."""
    if st.get("cloud") is not None and st.get("cloud_rgb") is not None:
        p, c = st["cloud"], st["cloud_rgb"]
        ok = np.isfinite(p).all(-1) & (p[:, 2] > 0)
        p, c = p[ok], c[ok]
        if not len(p):
            return None
        keep = p[:, 2] < np.percentile(p[:, 2], 99)
        p, c = p[keep], c[keep]
        if len(p) > n:
            idx = np.random.default_rng(0).choice(len(p), n, replace=False)
            p, c = p[idx], c[idx]
        st.pop("cloud_px", None)
        return {
            "p": np.round(p, 3).reshape(-1).tolist(),
            "c": c.astype(np.uint8).reshape(-1).tolist(),
            "v": np.full(len(p), 0.5).tolist(),
            "step": 0.005,
        }

    P = st["pts"]
    H, W = P.shape[:2]
    k = max(1, int(np.sqrt(H * W / n)))
    gy, gx = np.mgrid[k // 2:H:k, k // 2:W:k]
    ys, xs = gy.ravel(), gx.ravel()
    p = P[ys, xs]
    ok = np.isfinite(p).all(-1) & (p[:, 2] > 0)
    if st.get("valid") is not None:
        ok &= st["valid"][ys, xs].astype(bool)
    ys, xs, p = ys[ok], xs[ok], p[ok]
    if not len(ys):
        return None
    keep = p[:, 2] < np.percentile(p[:, 2], 99)
    ys, xs, p = ys[keep], xs[keep], p[keep]
    st["cloud_px"] = (ys, xs)
    c = st["img"][ys, xs]
    return {
        "p": np.round(p, 3).reshape(-1).tolist(),
        "c": c.reshape(-1).tolist(),
        "v": np.round(ys / H, 3).tolist(),
        "step": k / W,
    }


def p3(st: dict, px: tuple[int, int] | None) -> list[float] | None:
    if not px:
        return None
    x, y = px
    P = st["pts"]
    H, W = P.shape[:2]
    win = P[max(0, y - 6):min(H, y + 7), max(0, x - 6):min(W, x + 7)].reshape(-1, 3)
    win = win[np.isfinite(win).all(-1)]
    return np.round(np.median(win, 0), 3).tolist() if len(win) else None


def cloud_zones(st: dict) -> list[int] | None:
    if "cloud_px" not in st:
        return None
    ys, xs = st["cloud_px"]
    lab = np.full(len(ys), -1, dtype=np.int32)
    for i, o in enumerate(st["objects"]):
        if "mask" in o:
            lab[o["mask"][ys, xs]] = i
    return lab.tolist()


def extra_cams_view(st: dict) -> list[dict]:
    out = []
    for i, ec in enumerate(st.get("extra_cams", [])):
        out.append({
            "name": f"CAM{i + 1}",
            "px": ec["px"],
            "p3": p3(st, ec["px"]),
            "cm": ec.get("cm"),
        })
    return out


def view(st: dict, extra: dict | None = None) -> dict:
    img = A().render_overlay(st).copy()
    if st.get("stand_px"):
        cv2.circle(img, st["stand_px"], 16, (255, 196, 0), 4)
        cv2.circle(img, st["stand_px"], 4, (255, 196, 0), -1)
    for i, ec in enumerate(st.get("extra_cams", [])):
        px = ec["px"]
        cv2.drawMarker(img, px, (0, 230, 255), cv2.MARKER_DIAMOND, 26, 3)
        cv2.putText(img, f"CAM{i + 1}", (px[0] + 12, px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2)
    r = {
        "image": jpeg_url(img),
        "w": img.shape[1],
        "h": img.shape[0],
        "zones": zone_list(st),
        "categories": area_labels.CATEGORIES,
        "lasso": True,
        "capture": st.get("capture"),
        "camera": st.get("origin_px"),
        "stand": st.get("stand_px"),
        "stand_cm": st.get("stand_cm"),
        "extra_cams": extra_cams_view(st),
        "cloud_zone": cloud_zones(st),
        "cam3": p3(st, st.get("origin_px")),
        "stand3": p3(st, st.get("stand_px")),
    }
    r.update(extra or {})
    return r


# ================================================================== 1. 공간 스캔 API
_scan_lock = asyncio.Lock()
_scan_progress = None


class ScanProgress:
    def __init__(self, job):
        self.job = job
        self.quick = threading.Event()
        self.status = {}
        self.report("prepare", "공간 분석 준비 중")

    def report(self, stage, message=None, **details):
        # Publish a complete snapshot for the event loop from the inference thread.
        self.status = {**self.status, "stage": stage, "message": message or multiview.STAGES[stage],
                       "can_quick": stage in multiview.STAGES, **details}


@app.get("/api/scan/progress/{job}")
async def scan_progress(job: str):
    current = _scan_progress
    status = current.status if current and current.job == job else {"stage": "waiting"}
    return JSONResponse(status, headers={"Cache-Control": "no-store"})


@app.post("/api/scan/quick/{job}")
async def scan_quick(job: str):
    current = _scan_progress
    if not current or current.job != job or not current.status["can_quick"]:
        return {"accepted": False}
    current.quick.set()
    return {"accepted": True}


@app.post("/api/scan/photo")
async def scan_photo(files: list[UploadFile] = File(...), job: str = ""):
    """Keep model imports, decoding, inference and mesh generation off the WebSocket loop."""
    if _scan_lock.locked():
        raise HTTPException(409, "공간 복원이 이미 진행 중입니다. 완료 후 다시 시도하세요.")
    global _scan_progress
    async with _scan_lock:
        progress = _scan_progress = ScanProgress(job)
        try:
            result = await run_in_threadpool(_restore_scan, files, progress)
            progress.report("done", "3D 복원 완료")
            return result
        except (UnidentifiedImageError, Image.DecompressionBombError):
            raise HTTPException(400, "사진을 읽을 수 없습니다. JPG 또는 PNG로 변환해 다시 선택하세요.")
        except torch.cuda.OutOfMemoryError:
            raise HTTPException(503, "GPU 메모리가 부족합니다. 추적을 중지하고 정면 사진 한 장으로 다시 시도하세요.")
        except Exception as e:
            err(e)
        finally:
            if progress.status["stage"] != "done":
                progress.report("error", "복원 중 오류 발생")


def _restore_scan(files, progress=None):
    progress = progress or ScanProgress("")
    progress.report("decode", "입력 파일 읽는 중")
    t0 = time.perf_counter()
    scan = A()
    device = scan.DEVICE
    mode = "MoGe-2"
    notice = ""
    thumbnails = []
    has_video = False
    capture = {"sampled": 1, "used": 1, "reference": 1, "advice": "사진 한 장의 깊이는 추정치입니다. 실제 너비로 크기를 맞춰 주세요."}
    with tempfile.TemporaryDirectory(prefix="eyeview_scan_") as tmp:
        paths = []
        for i, f in enumerate(files):
            ext = Path(f.filename or "").suffix.lower()
            if ext in scan.VIDEO_EXT:
                progress.report("decode", "영상에서 선명한 화면 추출 중")
                has_video = True
                folder = Path(tmp) / str(i)
                folder.mkdir()
                video = folder / ("input" + ext)
                with video.open("wb") as out:
                    shutil.copyfileobj(f.file, out)
                frames = scan.video_frames(str(video), directory=folder)
                if not frames:
                    raise ValueError("영상에서 화면을 읽을 수 없습니다. 정면 사진 한 장을 선택하세요.")
                paths.extend(frames)
            else:
                with Image.open(f.file) as image:
                    photo = scan.fit_size(np.array(ImageOps.exif_transpose(image).convert("RGB")))
                if min(photo.shape[:2]) < 32:
                    raise ValueError("사진이 너무 작습니다. 부스 전체가 보이는 원본 사진을 선택하세요.")
                if len(files) == 1:
                    break
                path = Path(tmp) / f"{i}.png"
                Image.fromarray(photo).save(path)
                paths.append(str(path))
            if len(paths) >= 8:
                break

        if paths:
            progress.report("select", "시점 비교 및 기준 화면 선택 중")
            paths, capture = select_views(paths, video=has_video)
            with Image.open(paths[0]) as image:
                photo = np.array(image.convert("RGB"))
        st = None
        if len(paths) >= 2:
            try:
                area_labels.classifier.cache_clear()
                scan.release_scan_models()
                if S["st"] is not None:
                    S["st"]["sam_ready"] = False
                limit, compact = multiview.gpu_budget()
                if limit < 2:
                    raise multiview.SingleView("다중 시점용 GPU 메모리 부족" if device == "cuda" else "CUDA 미사용")
                if len(paths) > limit:
                    paths = multiview.choose_views(paths, limit)
                    capture.update(used=len(paths), advice="GPU 여유에 맞춰 시점을 골랐습니다. " + capture["advice"])
                progress.report("startup", sampled=capture["sampled"], used=len(paths))
                result = multiview.reconstruct(paths, Path(tmp), scan.MAX_SIDE, compact,
                                               progress.report, progress.quick)
                progress.report("scale", "기준 화면으로 실제 크기 추정 중")
                st, _ = scan.finish_multi(result, web=True)
                mode = "VGGT 다중시점"
            except Exception as exc:
                if isinstance(exc, multiview.SingleView):
                    cause = str(exc)
                elif isinstance(exc, torch.cuda.OutOfMemoryError):
                    cause = "GPU 메모리 부족"
                else:
                    cause = "다중 시점 정합 실패"
                capture.update(used=1, advice=f"{cause} · 기준 화면 한 장을 사용했습니다. 실제 너비로 크기를 맞춰 주세요.")
                notice = f"{cause} · "
                print(f"[scan] VGGT fallback ({type(exc).__name__}): {exc}", flush=True)
        if st is not None:
            # Only the actual model inputs. Never write these small previews to a scene.
            for path in paths:
                with Image.open(path) as image:
                    image.thumbnail((128, 96))
                    thumbnails.append(jpeg_url(np.asarray(image.convert("RGB")), q=78))
        if st is None:
            low_memory = device == "cuda" and multiview.gpu_memory()[0] < 2 * 1024**3
            if not low_memory:
                progress.report("single", notice + "기준 화면의 깊이 계산 중", used=1, sampled=capture["sampled"])
                try:
                    st, _ = scan.analyze(photo, scan.new_state(), web=True)
                except torch.cuda.OutOfMemoryError:
                    low_memory = True
            if low_memory:
                device = "cpu"
                scan.release_scan_models()
                torch.cuda.empty_cache()
                progress.report("single", "GPU 여유 부족 · CPU로 기준 화면 복원 중", used=1, sampled=capture["sampled"])
                st, _ = scan.analyze(photo, scan.new_state(), web=True, low_memory=True)
                notice += "CPU 절약 모드 · "

    progress.report("mesh", "사진을 3D 표면에 입히는 중")
    if not st["valid"].any():
        raise ValueError("깊이를 추정하지 못했습니다. 조명과 초점을 확인하고 정면 사진으로 다시 시도하세요.")
    st["stand_px"] = st["stand_cm"] = None
    st["extra_cams"] = []
    st["capture"] = capture
    result = view(st, {
        "cloud": {**(cloud(st) or {}), "mesh": web_scene.depth_mesh(st, booth=False)},
        "mode": mode,
        "views": thumbnails,
        "guides": area_tools.guides(st["img"]),
        "device": device,
    })
    result["msg"] = f"{notice}{mode} 3D 복원 완료 · {time.perf_counter() - t0:.1f}초 · 정면 카메라 위치를 클릭하세요"
    S["st"] = st
    return result


def _manual_area(st, mask, geometry, method):
    candidate = {"mask": mask, "bbox": cv2.boundingRect(mask.astype(np.uint8))}
    interest_areas.classify(st["img"], [candidate])
    category = candidate.get("category", area_labels.UNKNOWN)
    if category == area_labels.BACKGROUND:
        category = area_labels.UNKNOWN
    names = {o["name"] for o in st["objects"]}
    i = len(names) + 1
    while f"영역 {i:02d}" in names:
        i += 1
    obj = dict(geometry, name=f"영역 {i:02d}", kind=method, category=category, mask=mask, planar=True)
    obj.update({k: candidate[k] for k in ("options", "feature") if k in candidate})
    st["objects"].append(obj)
    return obj


def _add_sam_poster(st: dict, x: int, y: int) -> dict:
    """SAM 2.1 클릭으로 대상의 영역과 3D 크기를 추정."""
    if not st["sam_ready"]:
        A().sam().set_image(st["img"])
        st["sam_ready"] = True
    p = np.array([[x, y]], float)
    l = np.array([1], int)
    masks, scores, _ = A().sam().predict(point_coords=p, point_labels=l, multimask_output=True)
    best_m = None
    for idx in np.argsort(-scores):
        m = masks[idx].astype(bool)
        area = m.mean()
        if 0.002 <= area <= 0.35:
            best_m = m
            break
    if best_m is None:
        raise ValueError("대상이 불분명합니다. 박스를 그려 범위를 지정하세요.")
    s = A().summarize(st, best_m, poster=True)
    if s is None:
        raise ValueError("선택한 영역의 3D 깊이를 얻지 못했습니다. 조금 다른 곳을 눌러주세요.")
    return _manual_area(st, best_m, s, "영역(클릭)")


def _add_box_poster(st: dict, x0: int, y0: int, x1: int, y1: int, snap=False) -> dict:
    H, W = st["valid"].shape
    xa, xb = max(0, min(int(x0), int(x1))), min(W, max(int(x0), int(x1)))
    ya, yb = max(0, min(int(y0), int(y1))), min(H, max(int(y0), int(y1)))
    if xb - xa < 8 or yb - ya < 8:
        raise ValueError("박스를 조금 더 크게 드래그해주세요.")
    if snap:
        if not st["sam_ready"]:
            A().sam().set_image(st["img"])
            st["sam_ready"] = True
        box = (xa, ya, xb, yb)
        masks, scores, _ = A().sam().predict(box=np.asarray(box, np.float32), multimask_output=True)
        snapped = area_tools.snap_mask(masks, scores, box)
        if snapped is not None:
            size = A().summarize(st, snapped, poster=True)
            if size is not None:
                return _manual_area(st, snapped, size, "영역(자석)")
    m = np.zeros((H, W), dtype=bool)
    m[ya:yb, xa:xb] = True
    s = A().summarize(st, m, poster=True)
    if s is None:
        raise ValueError("드래그한 영역의 3D 깊이 점이 부족합니다.")
    return _manual_area(st, m, s, "영역(박스)")


def zones_from_centers(st: dict, centers_px: list[tuple[int, int]], h: float = 90.0) -> list[dict]:
    V = st["frame"].to_v(st["pts"].reshape(-1, 3)).reshape(st["pts"].shape)
    pts = [v for v in (A()._v_at(st, p) for p in centers_px) if v is not None]
    if not pts:
        return []
    pts = sorted(pts, key=lambda v: v[0])
    xs = sorted([float(v[0]) for v in pts] + [0.0])
    yc = float(np.median([v[1] for v in pts]))
    d = float(np.median([v[2] for v in pts]))
    zs = []
    for i, v in enumerate(pts):
        x = float(v[0])
        j = xs.index(x)
        gaps = ([x - xs[j - 1]] if j > 0 else []) + ([xs[j + 1] - x] if j + 1 < len(xs) else [])
        half = min(gaps) / 2 if gaps else 40.0
        mask = st["valid"] & (np.abs(V[..., 0] - x) < half) & (np.abs(V[..., 1] - yc) < h / 2) & (np.abs(V[..., 2] - d) < 25)
        zs.append({"name": f"포스터 {i + 1}", "kind": "포스터(중심)", "mask": mask, "x": x, "y": yc, "d": d, "w": 2 * half, "h": h, "depth": 10.0})
    return sorted(zs, key=lambda z: z["x"])


@app.post("/api/scan/point")
async def scan_point(p: dict):
    if _scan_lock.locked():
        raise HTTPException(409, "공간 분석이 끝난 뒤 다시 시도하세요.")
    async with _scan_lock:
        return await run_in_threadpool(_scan_point, p)


def _scan_point(p):
    st = S["st"]
    if st is None:
        raise HTTPException(400, "먼저 부스 사진을 올려주세요.")
    kind = p.get("kind", "camera")
    try:
        if kind == "camera":
            x, y = int(p["x"]), int(p["y"])
            st["origin_px"] = (x, y)
            A().rebuild_frame(st)
            try:
                A().align_to_wall(st)
            except Exception:
                pass
            st["objects"] = []
            st["centers_px"] = []
            st["extra_cams"] = []
            if st.get("stand_px"):
                v = A()._v_at(st, st["stand_px"])
                st["stand_cm"] = [round(float(t), 1) for t in v] if v is not None else None
        elif kind == "extra_cam":
            if st["frame"] is None:
                raise HTTPException(400, "정면 카메라(CAM0) 자리를 먼저 찍어주세요.")
            x, y = int(p["x"]), int(p["y"])
            v = A()._v_at(st, (x, y))
            if v is None:
                raise HTTPException(400, "그 지점의 깊이를 못 구했습니다. 조금 옆을 찍어주세요.")
            st.setdefault("extra_cams", []).append({"px": (x, y), "cm": [round(float(t), 1) for t in v]})
        elif kind == "stand":
            if st["frame"] is None:
                raise HTTPException(400, "카메라 자리를 먼저 찍어주세요.")
            x, y = int(p["x"]), int(p["y"])
            v = A()._v_at(st, (x, y))
            if v is None:
                raise HTTPException(400, "그 지점의 깊이를 못 구했습니다. 바닥을 다시 찍어주세요.")
            st["stand_px"] = (x, y)
            st["stand_cm"] = [round(float(t), 1) for t in v]
        elif kind == "sam_poster":
            if st["frame"] is None:
                raise HTTPException(400, "카메라 자리를 먼저 찍어주세요.")
            _add_sam_poster(st, int(p["x"]), int(p["y"]))
        elif kind in ("box", "lasso"):
            if st["frame"] is None:
                raise HTTPException(400, "카메라 자리를 먼저 찍어주세요.")
            replace = p.get("replace")
            if replace is not None and (type(replace) is not int or not 0 <= replace < len(st["objects"])):
                raise HTTPException(400, "수정할 영역을 다시 선택하세요.")
            if kind == "lasso":
                mask = area_tools.lasso_mask(p.get("points"), st["valid"].shape)
                size = A().summarize(st, mask, poster=True)
                if size is None:
                    raise ValueError("올가미 안의 깊이 정보가 부족합니다. 범위를 넓혀 주세요.")
                obj = _manual_area(st, mask, size, "영역(올가미)")
            else:
                obj = _add_box_poster(st, int(p["x0"]), int(p["y0"]), int(p["x1"]), int(p["y1"]),
                                      snap=p.get("snap") is True)
            if replace is not None:
                original = st["objects"][replace]
                obj["name"] = original["name"]
                obj["category"] = original.get("category", "안내물" if original.get("kind", "").startswith("포스터") else area_labels.UNKNOWN)
                st["objects"][replace] = st["objects"].pop()
            msg = {"영역(자석)": "자석으로 윤곽에 맞췄습니다.",
                   "영역(올가미)": "올가미로 선택했습니다. 시선은 선택 영역에서 계산한 3D 사각형으로 판정합니다.",
                   "영역(박스)": "그린 사각형을 그대로 사용합니다."}[obj["kind"]]
            return view(st, {"msg": msg})
        elif kind == "poster":
            if st["frame"] is None:
                raise HTTPException(400, "카메라 자리를 먼저 찍어주세요.")
            st.setdefault("centers_px", []).append((int(p["x"]), int(p["y"])))
            st["objects"] = zones_from_centers(st, st["centers_px"])
        elif kind == "undo":
            if st.get("objects"):
                st["objects"].pop()
            if st.get("centers_px"):
                st["centers_px"].pop()
        elif kind == "delete_zone":
            idx = int(p.get("index", -1))
            if 0 <= idx < len(st["objects"]):
                st["objects"].pop(idx)
        elif kind == "delete_cam":
            idx = int(p.get("index", -1))
            if 0 <= idx < len(st.get("extra_cams", [])):
                st["extra_cams"].pop(idx)
    except HTTPException:
        raise
    except Exception as e:
        err(e)
    return view(st)


def framed_posters(st: dict) -> list[dict]:
    """외곽선이 뚜렷한 포스터 열을 먼저 찾아 내부의 그림과 글자를 따로 세지 않는다."""
    gray = cv2.cvtColor(st["img"], cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 100)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    ox, oy = st["origin_px"]
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < h * w * .018:
            break
        quad = cv2.approxPolyDP(c, .02 * cv2.arcLength(c, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        x, y, bw, bh = cv2.boundingRect(quad)
        if area > h*w*.38 or area < .76*bw*bh or not .35 < bw/bh < 2:
            continue
        mask = cv2.fillConvexPoly(np.zeros_like(gray), quad, 1).astype(bool)
        if mask[oy, ox] or (mask & st["valid"]).sum() < .65*mask.sum():
            continue
        if any((mask & m["segmentation"]).sum() > .35*mask.sum() for m in candidates):
            continue
        candidates.append(dict(segmentation=mask, bbox=(x,y,bw,bh), predicted_iou=1.01))
        if len(candidates) == 20:
            break
    # 높이와 상단이 비슷한 두 개 이상의 사각형이 있는 경우만 자동 선택한다.
    return [m for m in candidates if any(
        other is not m and abs(other["bbox"][1]-m["bbox"][1]) < .22*m["bbox"][3]
        and .78 < other["bbox"][3]/m["bbox"][3] < 1.28 for other in candidates)]


@app.post("/api/scan/areas")
async def scan_areas(fine: bool = False):
    """Scan a mixed space without changing the compatibility poster-only route."""
    if _scan_lock.locked():
        raise HTTPException(409, "공간 분석이 진행 중입니다.")
    async with _scan_lock:
        st = S["st"]
        if st is None or st["frame"] is None:
            raise HTTPException(400, "먼저 사진에서 카메라 위치를 선택하세요.")
        t0 = time.perf_counter()

        def detect():
            return interest_areas.detect(A(), st, framed_posters(st), fine=fine)

        try:
            items, classified = await run_in_threadpool(detect)
        except torch.cuda.OutOfMemoryError:
            raise HTTPException(503, "GPU 메모리가 부족합니다. 추적을 중지하거나 개별 영역을 클릭해 주세요.")
        except Exception as e:
            err(e)
        if not items:
            raise HTTPException(400, "확실한 후보를 찾지 못했습니다. 대상을 직접 클릭하거나 박스를 그려 주세요.")
        st["objects"] = items
        st["centers_px"] = []
        count = sum(o["category"] != area_labels.UNKNOWN for o in items)
        note = f"{count}개 분류 제안" if classified else "분류 모델 없음 · 직접 분류해 주세요"
        return view(st, {"msg": f"영역 {len(items)}개 · {note} · {time.perf_counter()-t0:.1f}초"})


@app.post("/api/scan/auto_posters")
async def scan_auto_posters(fast: bool = True):
    """SAM 2.1 + 3D 벽면 법선 분석으로 부스 벽면의 포스터들을 자동 탐지."""
    st = S["st"]
    if st is None or st["frame"] is None:
        raise HTTPException(400, "사진과 정면 카메라 자리가 먼저 필요합니다.")
    t0 = time.time()

    def _run():
        try:
            A().align_to_wall(st)
        except Exception:
            pass
        fr = st["frame"]
        V = fr.to_v(st["pts"].reshape(-1, 3)).reshape(st["pts"].shape)
        ok = st["valid"] & np.isfinite(V).all(-1)
        H, W = ok.shape
        ox, oy = st["origin_px"]
        ms = framed_posters(st) if fast else []
        if not ms:
            ms = A().amg().generate(st["img"])
        cands = []
        for m in sorted(ms, key=lambda r: -r["predicted_iou"]):
            mask = m["segmentation"].astype(bool)
            area = mask.mean()
            if not 0.003 <= area <= 0.28:
                continue
            if mask[oy, ox]:
                continue
            bx, by, bw, bh = m["bbox"]
            if bx <= 2 or by <= 2 or bx + bw >= W - 2 or by + bh >= H - 2:
                continue
            fill = mask.sum() / max(bw * bh, 1)
            if fill < 0.45:
                continue
            if (mask & ok).sum() < 0.45 * mask.sum():
                continue
            if st.get("normal") is not None:
                nrm = st["normal"][mask & ok].mean(0)
                nrm /= np.linalg.norm(nrm) + 1e-9
                if abs(float(nrm @ fr.up)) > 0.62:
                    continue
            s = A().summarize(st, mask, poster=True)
            if s is None:
                continue
            if abs(s["d"]) > 160 or abs(s["x"]) > 380 or not (-140 <= s["y"] <= 180):
                continue
            if not (14.0 <= s["w"] <= 240.0 and 14.0 <= s["h"] <= 240.0):
                continue
            if any((mask & c["mask"]).sum() > 0.35 * min(mask.sum(), c["mask"].sum()) for c in cands):
                continue
            cands.append({"mask": mask, "kind": "포스터(자동)", **s})
        cands.sort(key=lambda c: (round(c["y"] / 60.0) * -1, c["x"]))
        for i, c in enumerate(cands):
            c["name"] = f"포스터 {i + 1}"
        return cands

    try:
        if _scan_lock.locked():
            raise HTTPException(409, "공간 분석이 진행 중입니다.")
        async with _scan_lock:
            cands = await run_in_threadpool(_run)
    except HTTPException:
        raise
    except Exception as e:
        err(e)
    if not cands:
        raise HTTPException(400, "포스터 후보를 자동으로 찾지 못했습니다. 포스터 위를 한 번씩 클릭(AI 분할)해보세요.")
    st["objects"] = cands
    return view(st, {"msg": f"포스터 {len(cands)}개 자동 탐지 완료 ({time.time() - t0:.1f}초)"})


@app.post("/api/scan/scale")
def scan_scale(p: dict):
    """특정 구역의 실제 가로 폭(cm)으로 3D 전체 스케일 보정."""
    st = S["st"]
    if st is None or not st["objects"]:
        raise HTTPException(400, "먼저 구역을 하나 이상 지정해주세요.")
    idx = int(p.get("index", 0))
    real_cm = float(p.get("real_cm", 0))
    if not (0 <= idx < len(st["objects"])) or real_cm <= 5:
        raise HTTPException(400, "올바른 구역과 실제 크기(cm)를 입력하세요.")
    meas = float(st["objects"][idx]["w"])
    if meas < 1:
        raise HTTPException(400, "측정 폭이 너무 작습니다.")
    k = real_cm / meas
    st["pts"] = st["pts"] * k
    st["scale"] = st.get("scale", 1.0) * k
    if st.get("cloud") is not None:
        st["cloud"] = st["cloud"] * k
    A().rebuild_frame(st)
    if st.get("stand_px"):
        v = A()._v_at(st, st["stand_px"])
        st["stand_cm"] = [round(float(t), 1) for t in v] if v is not None else None
    for ec in st.get("extra_cams", []):
        v = A()._v_at(st, ec["px"])
        if v is not None:
            ec["cm"] = [round(float(t), 1) for t in v]
    return view(st, {"cloud": {**(cloud(st) or {}), "mesh": web_scene.depth_mesh(st, booth=False)}, "msg": f"실제 크기 보정 ×{k:.2f} 적용 완료"})


@app.post("/api/scan/quick_preset")
def scan_quick_preset(p: dict):
    """사진 스캔 없이 어느 자리/전시장에서도 1초 만에 바로 테스트·시연할 수 있는 3D 배치 생성."""
    preset = p.get("preset", "desk2")
    pal = ["#4c8dff", "#3fcf8e", "#f5b041", "#c084fc"]
    if preset == "booth4":
        title = "전시 부스 4구역(기본)"
        slug = "booth4_quick"
        specs = [("구역 A", -105, 10, 0, 52, 75), ("구역 B", -42, 10, 0, 52, 75),
                 ("구역 C", 42, 10, 0, 52, 75), ("구역 D", 105, 10, 0, 52, 75)]
        stand = {"x": 0.0, "y": -85.0, "d": 150.0}
    else:
        title = "내 자리 좌·우 테스트"
        slug = "desk2_quick"
        specs = [("왼쪽 구역", -48, 5, 0, 54, 65), ("오른쪽 구역", 48, 5, 0, 54, 65)]
        stand = {"x": 0.0, "y": -60.0, "d": 80.0}

    zones = [
        {"name": nm, "x": float(x), "y": float(y), "d": float(d), "w": float(w), "h": float(h), "yaw": 0.0,
         "color": pal[i % len(pal)], "img": None}
        for i, (nm, x, y, d, w, h) in enumerate(specs)
    ]
    cams = [{"name": "CAM0", "x": 0.0, "y": 0.0, "d": 0.0, "yaw": 0.0, "pitch": 0.0}]
    out = SCENES / f"{slug}.json"
    out.write_text(json.dumps({"title": title, "units": "cm", "zones": zones, "cams": cams, "stand": stand}, ensure_ascii=False), encoding="utf-8")
    idx = SCENES / "index.json"
    lst = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []
    lst = [x for x in lst if x["file"] != out.name] + [{"file": out.name, "title": title, "t": int(time.time())}]
    idx.write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"file": out.name, "msg": f"'{title}' 생성 완료"}


@app.post("/api/scan/save")
def scan_save(p: dict):
    st = S["st"]
    if st is None or not st["objects"]:
        raise HTTPException(400, "관심 영역을 먼저 지정하세요.")
    edits = p.get("zones") or []
    names = p.get("names") or []
    try:
        categories = area_tools.categories_for_save(p.get("categories"), len(st["objects"]))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    for i, o in enumerate(st["objects"]):
        if i < len(names) and str(names[i]).strip():
            o["name"] = str(names[i]).strip()
        if i < len(edits) and isinstance(edits[i], dict):
            e = edits[i]
            if str(e.get("name", "")).strip():
                o["name"] = str(e["name"]).strip()
            for k in ("x", "y", "d", "w", "h", "yaw"):
                if k in e and e[k] is not None:
                    o[k] = float(e[k])

    obj_names = [o["name"] for o in st["objects"]]
    if len(set(obj_names)) != len(obj_names):
        raise HTTPException(400, "영역 이름이 겹칩니다.")
    if any(name.upper().startswith("CAM") or name == "카메라" for name in obj_names):
        raise HTTPException(400, "CAM으로 시작하는 이름과 카메라는 장치에 사용됩니다. 다른 영역 이름을 사용하세요.")

    title = (p.get("title") or "컴에듀니온 부스").strip()
    slug = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", title)[:40] or "scene"

    if slug.lower() in {"gallery", "board2z", "board4z", "index", "desk2_quick", "booth4_quick"}:
        slug = f"scan_{slug}"
    cams_cfg = [{"name": "CAM0", "x": 0.0, "y": 0.0, "d": 0.0, "yaw": 0.0, "pitch": 0.0}]
    for i, ec in enumerate(st.get("extra_cams", [])):
        if ec.get("cm"):
            cx, cy, cd = ec["cm"]
            cams_cfg.append({"name": f"CAM{i + 1}", "x": cx, "y": cy, "d": cd})

    A().SCENE_DIR = ROOT / "booth_vision" / "runtime" / "scene"
    A().export_scene(st)

    objs = [{k: float(o.get(k, 0.0)) for k in ("x", "y", "d", "w", "h", "yaw")} | {"name": o["name"]} for o in st["objects"]]
    for i, obj in enumerate(objs):
        source = st["objects"][i]
        default = "안내물" if source.get("kind", "").startswith("포스터") else area_labels.UNKNOWN
        obj["kind"] = categories[i] if categories else source.get("category", default)
    layout_payload = {"units": "cm", "objects": objs + [c for c in cams_cfg if c["name"] != "CAM0"]}
    (ROOT / "booth_vision" / "booth_layout.json").write_text(
        json.dumps(layout_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stand = dict(zip("xyd", st["stand_cm"])) if st.get("stand_cm") else None
    out = web_scene.build(A().SCENE_DIR, objs, SCENES / f"{slug}.json", n_pts=55000, title=title, cams=cams_cfg, stand=stand, mesh=web_scene.depth_mesh(st))
    return {"file": out.name, "msg": f"저장 완료: {title} · 영역 {len(objs)}개 · 카메라 {len(cams_cfg)}대"}


# ================================================================== 2. 장면 & 시스템 API
@app.get("/api/scenes")
async def scenes():
    idx = SCENES / "index.json"
    entries = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []
    return JSONResponse([{"file": "gallery.json", "title": "아이뷰 갤러리"}, *entries])


@app.get("/scenes/board2z.json")
def board_a():
    return load_scene(SCENES / "board2z.json")


@app.get("/scenes/board4z.json")
def board_b():
    return load_scene(SCENES / "board4z.json")


@app.get("/samples/index.json")
async def sample_index():
    index = SAMPLES / "index.json"
    return FileResponse(index) if index.is_file() else []


@app.get("/api/system")
async def system_info():
    has_gpu = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_gpu else None
    weights_ok = (ROOT / "models" / "L2CSNet_gaze360.pkl").exists()
    g = G()
    return {
        "cuda": has_gpu,
        "gpu_name": gpu_name,
        "l2cs_weights": weights_ok,
        "gaze_running": g.running,
        "side_profile": g.side_profile is not None,
        "cam_ids": g.cam_ids,
        "device": "CUDA GPU" if has_gpu else "CPU",
    }


@app.get("/api/cameras")
async def list_cameras():
    from engine import probe_cameras
    cams = await run_in_threadpool(probe_cameras, 5)
    return {"cameras": cams}


# ================================================================== 3. 실시간 다인원 시선 API
@app.post("/api/gaze/scene")
async def gaze_set_scene(p: dict):
    file = p.get("file")
    tol = float(p.get("tol", 0.0))
    if file:
        sp = SCENES / Path(file).name
        if not sp.exists():
            raise HTTPException(404, "장면 파일을 찾을 수 없습니다.")
        sc = load_scene(sp)
        G().configure_scene(sc.get("zones", []), sc.get("cams"), tol_deg=tol)
    elif "zones" in p:
        G().configure_scene(p["zones"], p.get("cams"), tol_deg=tol)
    return {"ok": True, "objects": len(G().tracker.objects), "cams": [c.name for c in G().cams]}


@app.post("/api/gaze/start")
async def gaze_start(p: dict):
    named = ""
    cam_ids = [int(x) for x in (p.get("cams") or [0])]
    hfovs = [float(x) for x in (p.get("hfovs") or [70.0] * len(cam_ids))]
    if len(hfovs) != len(cam_ids) or not all(0 < angle < 180 for angle in hfovs):
        raise HTTPException(400, "각 카메라의 수평 화각을 확인하세요.")
    flips = [(bool(f.get("x", False)), bool(f.get("y", False))) for f in (p.get("flips") or [{}] * len(cam_ids))]
    blur = bool(p.get("privacy_blur", False))
    tol = float(p.get("tol", 0.0))
    if G().running:
        await run_in_threadpool(G().stop_cameras)
    if p.get("scene"):
        sp = SCENES / Path(p["scene"]).name
        if sp.exists():
            sc = load_scene(sp)
            profile = sc.get("input") or {}
            if sys.platform == "win32" and profile.get("device") and not p.get("manual_camera"):
                from windows_camera import resolve_camera
                named = profile["device"]
                try:
                    cam_ids = [await run_in_threadpool(resolve_camera, named)]
                except (OSError, ValueError) as e:
                    err(e)
                hfovs = [float(profile["hfov"])]
                flips = flips[:1]
            G().configure_scene(sc.get("zones", []), sc.get("cams"), tol_deg=tol)
    if p.get("pitch") is not None:
        G().set_tilt(float(np.clip(p["pitch"], -45, 45)))
    G().tracker.stabilize = p.get("stabilize", True)
    G().side_assist = bool(p.get("side_assist", False))
    G().use_side_profile = bool(p.get("use_side_profile", True))
    try:
        det = await run_in_threadpool(G().detector)
        det.precise = bool(p.get("precise", det.use_cuda))
        await run_in_threadpool(G().start_cameras, cam_ids, hfovs, flips, blur, named=bool(named))
    except Exception as e:
        err(e)
    return {"ok": True, "cams": cam_ids, "camera_name": named,
            "device": "CUDA GPU" if G().detector().use_cuda else "CPU"}


@app.post("/api/gaze/stop")
async def gaze_stop():
    await run_in_threadpool(G().stop_cameras)
    return {"ok": True}


@app.post("/api/gaze/reset")
async def gaze_reset():
    g = G()
    with g.state_lock:
        g.start_calibration("reset")
        g.tracker.reset_stats()
        g.latest_state = {"people": [], "totals": {}, "active_count": 0, "fps": 0.0}
    return {"ok": True}


@app.post("/api/gaze/config")
async def gaze_config(p: dict):
    g = G()
    if "pitch" in p:
        with g.state_lock:
            g.set_tilt(float(np.clip(p["pitch"], -45, 45)))
    if "tol" in p:
        g.tracker.tol_deg = float(p["tol"])
    if "alert_sec" in p:
        g.tracker.alert_sec = float(p["alert_sec"])
    if "privacy_blur" in p:
        g.privacy_blur = bool(p["privacy_blur"])
    if "flip_x" in p or "flip_y" in p:
        fx = bool(p.get("flip_x", g.flips[0][0] if g.flips else False))
        fy = bool(p.get("flip_y", g.flips[0][1] if g.flips else False))
        g.flips = [(fx, fy) for _ in range(max(1, len(g.flips)))]
    if "hfov" in p:
        hv = float(p["hfov"])
        g.hfovs = [hv for _ in range(max(1, len(g.hfovs)))]
    return {"ok": True}


@app.post("/api/gaze/calibrate")
async def gaze_calibrate(p: dict):
    kind = p.get("kind", "lens")
    target = p.get("target")
    duration = float(p.get("duration", 2.0))
    if kind not in {"reset", "dist", "lens", "zone"}:
        raise HTTPException(400, "알 수 없는 보정 방식입니다.")
    try:
        with G().state_lock:
            G().start_calibration(kind, target, duration, p.get("person"))
    except ValueError as e:
        err(e)
    return {"ok": True, "kind": kind, "target": target}


@app.post("/api/gaze/verify")
async def gaze_verify(p: dict):
    target = p.get("target")
    duration = float(p.get("duration", 3.0))
    if not target:
        raise HTTPException(400, "검증할 포스터 이름을 선택하세요.")
    try:
        with G().state_lock:
            G().start_verify(target, duration, p.get("person"))
    except ValueError as e:
        err(e)
    return {"ok": True, "target": target}


@app.get("/api/gaze/preview.jpg")
async def gaze_preview():
    jpg = G().latest_preview_jpg
    if not jpg:
        return Response(status_code=204)
    return Response(content=jpg, media_type="image/jpeg")


# 반복 시연용으로 로컬 샘플 두 편의 분석 수치만 메모리에 보관한다.
_sample_results: dict[tuple, dict] = {}
_sample_lock = asyncio.Lock()


@app.post("/api/gaze/analyze_video")
async def gaze_analyze_video(
    scene_file: str = Form(""),
    sample_key: str = Form(""),
    full_rate: bool = Form(False),
    side_assist: bool = Form(False),
    use_side_profile: bool = Form(True),
    tol: float = Form(0.0),
    flip_x: bool = Form(False),
    file: UploadFile | None = File(None),
):
    """녹화 영상을 GPU 다인원 L2CS-Net 엔진으로 분석 (정답 시퀀스 없이 실제 3D 시선 판정)."""
    # 영상 재생이 라이브 관람객의 보정이나 집계에 영향을 주지 않도록 분리한다.
    from engine import GazeService
    g = GazeService()
    scene_stamp = None
    if scene_file:
        sp = SCENES / Path(scene_file).name
        if sp.exists():
            sc = load_scene(sp)
            scene_stamp = (sp.name, sp.stat().st_mtime_ns)
            g.configure_scene(sc.get("zones", []), sc.get("cams"), tol_deg=tol)
    g.flips = [(flip_x, False)]
    g.side_assist = side_assist
    g.use_side_profile = use_side_profile
    g.calibs.clear()

    if file is not None:
        g._detector = await run_in_threadpool(G().detector)
        raw = await file.read()
        with tempfile.TemporaryDirectory(prefix="eyeview_vid_") as tmp:
            vp = Path(tmp) / ("upload" + Path(file.filename or "upload.mp4").suffix)
            vp.write_bytes(raw)
            res = await run_in_threadpool(g.analyze_video_file, vp, 8.0)
            return res
    elif sample_key:
        vp = SAMPLES / Path(sample_key).name
        if not vp.exists():
            raise HTTPException(404, f"샘플 영상을 찾을 수 없습니다: {sample_key}")
        async with _sample_lock:
            g._detector = await run_in_threadpool(G().detector)
            key = (vp.name, vp.stat().st_mtime_ns, scene_stamp, tol, flip_x, full_rate, side_assist,
                   g.side_profile if use_side_profile else None, g._detector.precise)
            if key not in _sample_results:
                result = await run_in_threadpool(g.analyze_video_file, vp, 30.0 if full_rate else 8.0)
                if len(_sample_results) >= 2:
                    _sample_results.pop(next(iter(_sample_results)))
                _sample_results[key] = result
            return _sample_results[key]
    else:
        raise HTTPException(400, "분석할 영상 파일이나 샘플을 선택하세요.")


def _sample_frame_index(elapsed, fps, next_frame, total):
    """카메라처럼 밀린 프레임은 건너뛰고 최신 프레임을 처리한다."""
    return min(total - 1, max(next_frame, int(elapsed * fps)))


@app.websocket("/ws/gaze/sample/{sample_key}")
async def stream_sample(ws: WebSocket, sample_key: str, tol: float = 0, flip_x: bool = False,
                        side_assist: bool = False, use_side_profile: bool = True):
    """원본 속도 입력으로 실시간 경로를 측정한다. 결과 캐시와 정답 순서는 참조하지 않는다."""
    await ws.accept()
    index = SAMPLES / "index.json"
    items = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []
    item = next((i for i in items if i["file"] == sample_key), None)
    if not item or not 0 <= tol <= 25:
        await ws.close(code=1008)
        return
    if G().running or _sample_lock.locked():
        await ws.send_json({"error": "카메라나 다른 분석이 실행 중입니다."})
        await ws.close()
        return

    from engine import GazeService
    async with _sample_lock:
        cap = cv2.VideoCapture(str(SAMPLES / Path(sample_key).name))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not (0 < fps <= 240) or not total:
                raise ValueError("영상 정보를 읽을 수 없습니다.")
            scene = load_scene(SCENES / Path(item["scene"]).name)
            service = GazeService()
            service.configure_scene(scene["zones"], scene.get("cams"), tol_deg=tol)
            service.flips = [(flip_x, False)]
            service.privacy_blur = True
            service.side_assist = side_assist
            service.use_side_profile = use_side_profile
            service._detector = await run_in_threadpool(G().detector)
            # 첫 추론의 커널 초기화 시간은 분리한다. 트래커에 첫 프레임을 미리 넣지 않는다.
            ok, first = cap.read()
            if not ok:
                raise ValueError("첫 프레임을 읽을 수 없습니다.")
            await run_in_threadpool(service.detector().detect, first)
            await ws.send_json({"start": True, "total": total, "source_fps": fps})
            start = time.perf_counter()
            previous = -1
            processed = detected = 0
            timings = []
            while previous + 1 < total:
                if G().running:
                    raise ValueError("실시간 카메라가 시작되어 영상 검사를 종료합니다.")
                due = (previous + 1) / fps
                await asyncio.sleep(max(0, start + due - time.perf_counter()))
                idx = _sample_frame_index(time.perf_counter() - start, fps, previous + 1, total)
                if idx == 0:
                    frame = first
                else:
                    for _ in range(idx - previous - 1):
                        cap.grab()
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("영상을 끝까지 읽지 못했습니다.")
                # 실제 카메라와 동일한 검출·추적·통계·블러 미리보기 생성. 얼굴 이미지는 전송하지 않는다.
                dt = min((idx - previous) / fps, .1)
                state = await run_in_threadpool(service.process_frames, [frame], idx / fps, dt, True)
                processed += 1
                detected += int(state["active_count"] > 0)
                previous = idx
                elapsed = time.perf_counter() - start
                timings.append(state["process_ms"])
                state.update(frame=idx, processed=processed, detected=detected, dropped=idx+1-processed,
                             fps=round(processed / max(elapsed, (idx+1)/fps), 1),
                             lag_ms=round(1000 * (elapsed - idx / fps), 1))
                await ws.send_json(state)
            await ws.send_json({"done": True, "processed": processed, "dropped": total-processed,
                                "detected": detected, "fps": state["fps"],
                                "p95_ms": round(float(np.percentile(timings, 95)), 1)})
        except (WebSocketDisconnect, OSError):
            return
        except Exception as exc:
            print("sample stream:", type(exc).__name__, str(exc)[:150])
            await ws.send_json({"error": str(exc) if isinstance(exc, ValueError) else "실시간 영상 분석 실패"})
        finally:
            cap.release()
    await ws.close()


@app.websocket("/ws/gaze")
async def ws_gaze(ws: WebSocket):
    await ws.accept()
    g = G()
    last_time = None
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.006 if g.running else 0.025)
                data = json.loads(msg)
                if data.get("type") == "frame" and data.get("image"):
                    b64 = data["image"].split(",")[-1]
                    arr = np.frombuffer(base64.b64decode(b64), np.uint8)
                    fr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if fr is not None:
                        st = await run_in_threadpool(g.process_frames, [fr], None, None, True)
                        payload = dict(st)
                        if g.latest_preview_jpg:
                            payload["preview"] = "data:image/jpeg;base64," + base64.b64encode(g.latest_preview_jpg).decode()
                        await ws.send_text(json.dumps(payload, ensure_ascii=False))
                    continue
            except asyncio.TimeoutError:
                pass

            if g.running:
                with g._lock:
                    payload = dict(g.latest_state)
                    preview = g.latest_preview_jpg
                if payload.get("t") == last_time:
                    continue
                last_time = payload.get("t")
                if preview:
                    payload["preview"] = "data:image/jpeg;base64," + base64.b64encode(preview).decode()
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
                await asyncio.sleep(0)
            else:
                await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


if (ROOT / "web_demo" / "mediapipe").is_dir():
    app.mount("/mp", StaticFiles(directory=str(ROOT / "web_demo" / "mediapipe")), name="mp")


@app.get("/face_landmarker.task")
async def model():
    return FileResponse(ROOT / "web_demo" / "face_landmarker.task")


app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")


class EyeViewServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started and "--open" in sys.argv:
            import webbrowser
            url = f"http://{self.config.host}:{self.config.port}/"
            if not await asyncio.to_thread(webbrowser.open, url):
                print(f"브라우저에서 직접 열어 주세요  {url}")


if __name__ == "__main__":
    EyeViewServer(uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning")).run()
