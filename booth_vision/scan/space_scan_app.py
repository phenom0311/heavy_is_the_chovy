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
from geometry import fit_floor_plane, BoothFrame, summarize_object
LAYOUT_PATH = Path(__file__).resolve().parents[1] / "booth_layout.json"   # contracts/README.md 참고

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
# 속도는 사진 크기가 좌우함. vits나 낮은 MOGE_RES는 더 빠르지 않으면서 물체 크기가 달라지므로 기본으로 쓰지 않는다
MOGE_ID = os.environ.get("MOGE_ID", "Ruicheng/moge-2-vitb-normal" if DEVICE == "cpu" else "Ruicheng/moge-2-vitl-normal")
SAM_ID = os.environ.get("SAM_ID", "facebook/sam2.1-hiera-tiny")
MAX_SIDE = int(os.environ.get("SCAN_MAX_SIDE", "1280"))        # 사진 긴 변 상한(px)
MOGE_RES = int(os.environ.get("MOGE_RES", "9"))                # MoGe resolution_level (0~9)
AMG_POINTS = int(os.environ.get("AMG_POINTS", "24"))
COLORS = [(88, 166, 255), (63, 185, 80), (247, 120, 186), (210, 153, 34), (163, 113, 247), (57, 197, 207), (255, 123, 114), (227, 179, 65)]

_moge = _sam = _amg = _font = None


def moge():
    global _moge
    if _moge is None:
        try:
            from moge.model.v2 import MoGeModel
        except ImportError:                       # 구버전 설치 시 MoGe-1로 대체
            from moge.model.v1 import MoGeModel
        _moge = MoGeModel.from_pretrained(MOGE_ID).to(DEVICE).eval()
    return _moge


def sam():
    global _sam
    if _sam is None:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _sam = SAM2ImagePredictor.from_pretrained(SAM_ID, device=DEVICE)
    return _sam


def amg():
    global _amg
    if _amg is None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        _amg = SAM2AutomaticMaskGenerator(sam().model, points_per_side=AMG_POINTS, pred_iou_thresh=0.8,
                                          stability_score_thresh=0.9, min_mask_region_area=800)
    return _amg


# ------------------------------------------------------------------ 상태
def new_state():
    return {"img": None, "pts": None, "valid": None, "normal": None, "up": None,
            "origin_px": None, "frame": None, "yaw_adj": 0.0, "sam_ready": False,
            "prompts": [], "objects": [], "candidates": []}


# ------------------------------------------------------------------ 1. 3D 복원
def fit_size(img):
    scale = MAX_SIDE / max(img.shape[:2])
    if scale >= 1:
        return img
    import cv2
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def analyze(img, st):
    if img is None:
        raise gr.Error("부스 전체 사진을 먼저 넣어주세요.")
    t0 = time.perf_counter()
    img = fit_size(img)
    st = new_state(); st["img"] = img
    t = torch.tensor(img / 255.0, dtype=torch.float32, device=DEVICE).permute(2, 0, 1)
    out = moge().infer(t, resolution_level=MOGE_RES, use_fp16=(DEVICE == "cuda"))
    pts = out["points"].float().cpu().numpy()                     # (H,W,3) 미터, OpenCV 좌표
    valid = out["mask"].cpu().numpy().astype(bool) if "mask" in out else np.isfinite(pts).all(-1)
    st["pts"], st["valid"] = pts, valid & np.isfinite(pts).all(-1)
    st["normal"] = out["normal"].float().cpu().numpy() if "normal" in out else None
    try:
        st["up"], _ = fit_floor_plane(pts[st["valid"]])
    except RuntimeError as e:                                     # 바닥이 안 보이는 사진: 원인을 화면에 표시
        raise gr.Error(str(e))
    msg = f"3D 복원 완료 · {time.perf_counter() - t0:.1f}초 · {img.shape[1]}x{img.shape[0]} · 장치 {DEVICE} · 모델 {MOGE_ID}\n다음: '정면 카메라 위치' 모드로 사진 속 정면 카메라를 클릭하세요."
    return st, render_overlay(st), msg, plot3d(st), plan(st), table(st)


# ------------------------------------------------------------------ 2. 클릭 처리
def on_click(mode, st, evt: gr.SelectData):
    if st["pts"] is None:
        raise gr.Error("먼저 '사진 분석'을 눌러주세요.")
    x, y = evt.index
    if mode == "정면 카메라 위치":
        st["origin_px"] = (x, y)
        rebuild_frame(st)
        msg = "원점 설정 완료. 이제 '자동 영역 제안'을 누르거나, '+점/−점'으로 물체를 직접 지정하세요."
    else:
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
    for o in st["objects"]:
        o.update(summarize_object(st["frame"].to_v(st["pts"][o["mask"] & st["valid"]])) or {})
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
    m = preview_mask(st)
    if m is None:
        raise gr.Error("물체 위를 '+점'으로 클릭해주세요.")
    add_object(st, name or f"영역{len(st['objects'])+1}", m)
    st["prompts"] = []
    return st, render_overlay(st), "물체 추가됨", plot3d(st), plan(st), table(st)


def add_object(st, name, mask):
    s = summarize_object(st["frame"].to_v(st["pts"][mask & st["valid"]]))
    if s is None:
        return
    st["objects"].append({"name": name, "mask": mask, **s})


def clear_prompts(st):
    st["prompts"] = []
    return st, render_overlay(st), "점 초기화"


# ------------------------------------------------------------------ 3. 자동 영역 제안
def auto_propose(st, max_n):
    if st["frame"] is None:
        raise gr.Error("먼저 정면 카메라 위치를 클릭해주세요.")
    H, W = st["valid"].shape
    ms = amg().generate(st["img"])
    fr = st["frame"]; cands = []
    for m in sorted(ms, key=lambda r: -r["area"]):
        mask = m["segmentation"].astype(bool)
        area = mask.mean()
        if area < 0.004 or area > 0.25:                       # 너무 작거나(잡음) 너무 큰(벽 전체) 영역 제외
            continue
        s = summarize_object(fr.to_v(st["pts"][mask & st["valid"]]))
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


def export(st):
    if not st["objects"]:
        raise gr.Error("저장할 물체가 없습니다.")
    names = [o["name"] for o in st["objects"]]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:                                                   # gaze가 이름을 키로 집계하므로 중복되면 합쳐짐
        raise gr.Error(f"이름이 겹칩니다: {', '.join(dup)}")
    data = {"units": "cm", "frame": "visitor: X=visitor right, Y=up, D=toward visitor; origin=front camera lens",
            "objects": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in o.items() if k in
                         ("name", "kind", "x", "y", "d", "w", "h", "depth")} for o in st["objects"]]}
    path = str(LAYOUT_PATH)   # gaze_tracker가 바로 읽는 위치
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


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
        for o in st["objects"]:
            ys, xs = np.nonzero(o["mask"])
            draw.text((int(xs.mean()), int(ys.mean())), o["name"], font=font, fill=(255, 255, 255), anchor="mm",
                      stroke_width=2, stroke_fill=(0, 0, 0))
        img = np.array(pil)
    for x, y, l in st["prompts"]:
        cv2.circle(img, (int(x), int(y)), 9, (0, 255, 0) if l else (255, 0, 0), -1)
    if st["origin_px"]:
        cv2.drawMarker(img, st["origin_px"], (255, 255, 0), cv2.MARKER_STAR, 34, 3)
    return img


def plot3d(st, n=12000):
    fig = go.Figure()
    if st["pts"] is not None and st["frame"] is not None:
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
                                 aspectmode="data", bgcolor="#0d1117"), paper_bgcolor="#0d1117",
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
                "3) **자동 영역 제안** 또는 '+점/−점' 클릭 후 **물체 확정** → 4) 표에서 이름·좌표 수정 후 **표 수정 반영** → 5) **배치 저장**")
    st = gr.State(new_state())
    with gr.Row():
        with gr.Column(scale=3):
            inp = gr.Image(label="부스 전체 사진", type="numpy")
            btn = gr.Button("사진 분석 (3D 복원)", variant="primary")
            view = gr.Image(label="여기를 클릭해서 지정", type="numpy", interactive=False)
            mode = gr.Radio(["정면 카메라 위치", "물체 +점", "물체 −점"], value="정면 카메라 위치", label="클릭 모드")
            with gr.Row():
                name = gr.Textbox(label="물체 이름", placeholder="예: GPUBASE 패널")
                conf = gr.Button("물체 확정"); clr = gr.Button("점 초기화")
            with gr.Row():
                nprop = gr.Slider(2, 12, value=6, step=1, label="자동 제안 최대 개수")
                auto = gr.Button("자동 영역 제안", variant="primary")
            msg = gr.Textbox(label="안내", lines=2)
        with gr.Column(scale=3):
            p3 = gr.Plot(label="3D 점지도 (드래그로 회전)")
            pl = gr.Plot(label="배치도")
    with gr.Row():
        tbl = gr.Dataframe(headers=["이름", "X(cm)", "Y(cm)", "D(cm)", "폭", "높이"], datatype=["str", "number", "number", "number", "number", "number"],
                           interactive=True, label="영역 목록 — 숫자를 고치면 3D 위치가 수정됩니다. 이름을 비우면 삭제.", col_count=(6, "fixed"))
    with gr.Row():
        yaw = gr.Slider(-45, 45, value=0, step=1, label="정면 방향 미세 회전(°) — 배치도가 비뚤면 조정")
        app = gr.Button("표 수정 반영"); exp = gr.Button("배치 저장 (booth_layout.json)", variant="primary"); fout = gr.File(label="저장 파일")

    outs = [st, view, msg, p3, pl, tbl]
    btn.click(analyze, [inp, st], outs)
    view.select(on_click, [mode, st], outs)
    conf.click(confirm_object, [name, st], outs)
    clr.click(clear_prompts, [st], [st, view, msg])
    auto.click(auto_propose, [st, nprop], outs)
    app.click(apply_table, [tbl, yaw, st], outs)
    exp.click(export, [st], [fout])

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(LAYOUT_PATH)])             # 저장 파일이 실행 폴더 밖에 있어도 내려받기 칸에 표시
