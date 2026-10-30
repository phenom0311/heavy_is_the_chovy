"""③ 시선 뷰어: 공간 스캔 결과(3D 점지도 + 구역 사진) 위에 사람 위치·시선 광선·바라보는 구역을 보여준다.

  - 시뮬레이션 탭: 사람 위치(좌우·거리·눈높이)와 고개 각도를 움직이면 시선 광선과 '지금 보는 구역'이 바뀐다
                  "이 구역 바라보기"를 누르면 그 구역을 보는 각도로 자동 설정(발표 시연용)
  - 실시간 탭: 시선 추적(run_gaze*.bat)이 쓰는 runtime/live_state.json을 0.7초마다 읽어 실제 사람들을 표시

입력: booth_vision/booth_layout.json, booth_vision/runtime/scene/(points.npz, zones.json, zone_N.jpg)
      → 공간 스캔 앱에서 '배치 저장'을 누르면 생김
실행: run_viewer.bat → http://127.0.0.1:7861
"""
from __future__ import annotations
import base64, json, math, sys, time
from pathlib import Path
import numpy as np
import gradio as gr
import plotly.graph_objects as go

BV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BV / "common"))
from geometry import ray_from_angles, angles_of, hit_test

LAYOUT = BV / "booth_layout.json"
SCENE = BV / "runtime" / "scene"
LIVE = BV / "runtime" / "live_state.json"
COLORS = [(88, 166, 255), (63, 185, 80), (247, 120, 186), (210, 153, 34), (163, 113, 247), (57, 197, 207), (255, 123, 114), (227, 179, 65)]
DEMO = [{"name": n, "x": x, "y": 10, "d": 0, "w": 45, "h": 60} for n, x in zip("ABCD", [-110, -55, 55, 110])]


# ------------------------------------------------------------------ 데이터 읽기
def load():
    objs = [o for o in json.loads(LAYOUT.read_text(encoding="utf-8"))["objects"] if not str(o["name"]).upper().startswith("CAM")] \
        if LAYOUT.exists() else [dict(o) for o in DEMO]
    zinfo = {}
    if (SCENE / "zones.json").exists():
        for i, z in enumerate(json.loads((SCENE / "zones.json").read_text(encoding="utf-8"))["zones"]):
            zinfo[z["name"]] = z
    for i, o in enumerate(objs):
        z = zinfo.get(o["name"], {})
        o["color"] = tuple(z.get("color", COLORS[i % len(COLORS)]))
        o["image"] = str(SCENE / z["image"]) if z.get("image") and (SCENE / z["image"]).exists() else None
    pts = None
    if (SCENE / "points.npz").exists():
        d = np.load(SCENE / "points.npz"); pts = (d["v"].astype(np.float32), d["rgb"])
    return objs, pts


OBJS, PTS = load()
CAMS = [o for o in (json.loads(LAYOUT.read_text(encoding="utf-8"))["objects"] if LAYOUT.exists() else [])
        if str(o["name"]).upper().startswith("CAM")]


def reload():
    global OBJS, PTS
    OBJS, PTS = load()
    src = "공간 스캔 결과" if LAYOUT.exists() else "예시 배치(공간 스캔에서 '배치 저장'을 먼저 하세요)"
    return (f"불러옴: {src} · 구역 {len(OBJS)}개 · 점 {0 if PTS is None else len(PTS[0]):,}개",
            gr.update(choices=[o["name"] for o in OBJS], value=OBJS[0]["name"] if OBJS else None))


# ------------------------------------------------------------------ 그리기
def rgb(c, a=1.0):
    return f"rgba({c[0]},{c[1]},{c[2]},{a})"


def ray_end(head, ray, hit):
    """광선 길이: 보는 구역이 있으면 그 구역 면까지, 없으면 카메라 면(D=0)까지(최대 4m)."""
    if hit is not None and abs(ray[2]) > 1e-3:
        t = (hit["d"] - head[2]) / ray[2]
        if t > 0: return head + ray * t
    t = (-head[2] / ray[2]) if ray[2] < -1e-3 else 300
    return head + ray * min(max(t, 30), 400)


def scene_fig(people, n_pts=15000):
    """people: [(이름, head(3,), ray(3,), hit|None)]"""
    fig = go.Figure()
    if PTS is not None:
        V, C = PTS
        if len(V) > n_pts:
            idx = np.random.default_rng(0).choice(len(V), n_pts, replace=False); V, C = V[idx], C[idx]
        fig.add_trace(go.Scatter3d(x=V[:, 0], y=V[:, 2], z=V[:, 1], mode="markers", hoverinfo="skip",
                                   marker=dict(size=1.6, color=[f"rgb({r},{g},{b})" for r, g, b in C], opacity=0.55), name="부스"))
    looked = {h["name"] for *_, h in people if h is not None}
    for o in OBJS:                                            # 구역 = 반투명 판, 보고 있으면 진하게
        x0, x1, y0, y1, d = o["x"] - o["w"] / 2, o["x"] + o["w"] / 2, o["y"] - o["h"] / 2, o["y"] + o["h"] / 2, o["d"]
        on = o["name"] in looked
        fig.add_trace(go.Mesh3d(x=[x0, x1, x1, x0], y=[d] * 4, z=[y0, y0, y1, y1], i=[0, 0], j=[1, 2], k=[2, 3],
                                color=rgb(o["color"]), opacity=0.75 if on else 0.22, hoverinfo="name", name=o["name"]))
        fig.add_trace(go.Scatter3d(x=[x0, x1, x1, x0, x0], y=[d] * 5, z=[y0, y0, y1, y1, y0], mode="lines", hoverinfo="skip",
                                   line=dict(color=rgb(o["color"]), width=8 if on else 3), showlegend=False))
        fig.add_trace(go.Scatter3d(x=[o["x"]], y=[d], z=[y1 + 8], mode="text", text=[f"<b>{o['name']}</b>"], hoverinfo="skip",
                                   textfont=dict(size=18 if on else 13, color=rgb(o["color"])), showlegend=False))
    fig.add_trace(go.Scatter3d(x=[0] + [c["x"] for c in CAMS], y=[0] + [c["d"] for c in CAMS], z=[0] + [c["y"] for c in CAMS],
                               mode="markers+text", text=["정면 카메라"] + [c["name"] for c in CAMS], textposition="bottom center",
                               marker=dict(size=7, color="white", symbol="diamond", line=dict(color="black", width=1)), hoverinfo="skip"))
    for name, head, ray, hit in people:
        c = rgb(hit["color"]) if hit else "rgba(160,160,160,1)"
        e = ray_end(head, ray, hit)
        fig.add_trace(go.Scatter3d(x=[head[0], e[0]], y=[head[2], e[2]], z=[head[1], e[1]], mode="lines",
                                   line=dict(color=c, width=9), hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=[head[0], head[0]], y=[head[2], head[2]], z=[head[1], head[1] - 140], mode="lines",
                                   line=dict(color="rgba(200,200,200,0.5)", width=5), hoverinfo="skip"))   # 몸(서 있는 사람)
        fig.add_trace(go.Scatter3d(x=[head[0]], y=[head[2]], z=[head[1]], mode="markers+text", text=[name], textposition="top center",
                                   marker=dict(size=12, color=c, line=dict(color="white", width=2)), textfont=dict(color="white", size=14),
                                   hoverinfo="skip"))
        if hit is not None:
            fig.add_trace(go.Scatter3d(x=[e[0]], y=[e[2]], z=[e[1]], mode="markers", marker=dict(size=9, color=c, symbol="circle-open"),
                                       hoverinfo="skip"))
    fig.update_layout(scene=dict(xaxis_title="X 방문객 오른쪽(cm)", yaxis_title="D 방문객 쪽(cm)", zaxis_title="Y 위(cm)",
                                 aspectmode="data", bgcolor="#0b0f14",
                                 # D축을 뒤집어야 방문객 시점에서 좌우가 사진과 같음(뒤집지 않으면 거울상)
                                 xaxis=dict(color="#8b949e", gridcolor="#21262d", backgroundcolor="#0b0f14"),
                                 yaxis=dict(color="#8b949e", gridcolor="#21262d", backgroundcolor="#0b0f14", autorange="reversed"),
                                 zaxis=dict(color="#8b949e", gridcolor="#21262d", backgroundcolor="#0b0f14"),
                                 camera=dict(eye=dict(x=0.3, y=-1.35, z=0.55), up=dict(x=0, y=0, z=1))),
                      paper_bgcolor="#0b0f14", font_color="#e6edf3", height=620, margin=dict(l=0, r=0, t=0, b=0),
                      showlegend=False, uirevision="keep")     # 새로 그려도 돌려둔 시점 유지
    return fig


def img_tag(path, h=260):
    if not path: return ""
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{b}" style="max-height:{h}px;max-width:100%;border-radius:10px;display:block;margin:auto">'


def card(name, hit, ang, dist, dwell=None):
    if hit is None:
        return (f'<div style="padding:18px;border-radius:14px;background:#161b22;color:#8b949e;font-size:18px;text-align:center">'
                f'{name}: 어떤 구역도 보고 있지 않음<br><span style="font-size:13px">가장 가까운 구역까지 {ang:.0f}° 벗어남</span></div>')
    c = rgb(hit["color"])
    dw = f" · {dwell:.1f}초째" if dwell else ""
    return (f'<div style="padding:16px;border-radius:14px;background:#0d1117;border:3px solid {c};box-shadow:0 0 28px {c}">'
            f'<div style="color:#8b949e;font-size:14px">{name} 지금 보는 곳{dw}</div>'
            f'<div style="color:{c};font-size:40px;font-weight:800;margin:4px 0 10px">{hit["name"]}</div>'
            f'{img_tag(hit.get("image"))}'
            f'<div style="color:#8b949e;font-size:13px;margin-top:8px">거리 {dist:.0f}cm · 구역 가장자리 기준 각도 차 {max(ang, 0):.0f}°</div></div>')


# ------------------------------------------------------------------ 시뮬레이션
def simulate(px, pd, py, yaw, pitch, tol):
    head = np.array([px, py, pd], float)
    ray = ray_from_angles(yaw, pitch)
    hit, ang = hit_test(head, ray, OBJS, tol)
    return scene_fig([("방문객", head, ray, hit)]), card("방문객", hit, ang, float(np.linalg.norm(head)))


def look_at(name, px, pd, py):
    o = next((o for o in OBJS if o["name"] == name), None)
    if o is None: return gr.update(), gr.update()
    y, p = angles_of(np.array([o["x"], o["y"], o["d"]]) - np.array([px, py, pd]))
    return round(y, 1), round(p, 1)


# ------------------------------------------------------------------ 실시간
def live(tol):
    if not LIVE.exists():
        return scene_fig([]), "<div style='color:#8b949e'>runtime/live_state.json 없음 → 시선 추적(run_gaze_multi.bat)을 먼저 실행하세요</div>", ""
    try:
        s = json.loads(LIVE.read_text(encoding="utf-8"))
    except Exception:
        return gr.update(), gr.update(), gr.update()
    stale = time.time() - s.get("t", 0) > 3
    people, cards = [], []
    for p in s.get("people", []):
        head = np.array(p["pos_cm"], float); ray = ray_from_angles(p["yaw"], p["pitch"])
        hit = next((o for o in OBJS if o["name"] == p.get("looking_at")), None)
        _, ang = hit_test(head, ray, OBJS, tol)
        people.append((f"#{p['id']}", head, ray, hit))
        cards.append(card(f"#{p['id']}", hit, ang, float(np.linalg.norm(head)), p.get("dwell", {}).get(p.get("looking_at"), None)))
    tot = s.get("totals", {}); mx = max(tot.values()) if tot else 1
    bars = "".join(f'<div style="margin:4px 0"><span style="display:inline-block;width:90px;color:#e6edf3">{k}</span>'
                   f'<span style="display:inline-block;height:14px;width:{220 * v / (mx or 1):.0f}px;background:{rgb(next((o["color"] for o in OBJS if o["name"] == k), (120, 120, 120)))};border-radius:4px"></span>'
                   f'<span style="color:#8b949e"> {v:.0f}초</span></div>' for k, v in sorted(tot.items(), key=lambda kv: -kv[1]))
    head = "<div style='color:#f0883e'>시선 추적이 멈춤(3초 넘게 갱신 없음)</div>" if stale else ""
    return scene_fig(people, n_pts=8000), head + ("".join(cards) or "<div style='color:#8b949e'>사람이 안 보임</div>"), \
        f"<div style='padding:10px'><b>누적 응시 시간</b>{bars}</div>"


# ------------------------------------------------------------------ 화면
with gr.Blocks(title="시선 뷰어") as demo:
    gr.Markdown("## ③ 시선 뷰어 — 부스 3D 위에서 누가 어디를 보는지")
    with gr.Row():
        info = gr.Markdown(); rl = gr.Button("스캔 결과 다시 불러오기", scale=0)
    with gr.Tab("시뮬레이션"):
        with gr.Row():
            with gr.Column(scale=5):
                fig = gr.Plot(label="부스 3D (드래그로 회전)")
            with gr.Column(scale=3):
                crd = gr.HTML()
                tgt = gr.Dropdown(label="이 구역 바라보기", choices=[o["name"] for o in OBJS])
                px = gr.Slider(-250, 250, value=-40, step=5, label="방문객 좌우 위치 X (cm)")
                pd = gr.Slider(40, 350, value=150, step=5, label="카메라에서 떨어진 거리 D (cm)")
                py = gr.Slider(-80, 120, value=35, step=5, label="눈높이 Y (cm, 정면 카메라 기준)")
                yaw = gr.Slider(-70, 70, value=10, step=1, label="고개 좌우 yaw (° · +는 방문객 오른쪽)")
                pitch = gr.Slider(-50, 40, value=-8, step=1, label="고개 위아래 pitch (° · +는 위)")
                tol = gr.Slider(0, 20, value=10, step=1, label="판정 허용각 (°)")
        ins = [px, pd, py, yaw, pitch, tol]
        for c in ins:
            c.change(simulate, ins, [fig, crd])
        tgt.change(look_at, [tgt, px, pd, py], [yaw, pitch])
    with gr.Tab("실시간 (시선 추적 연결)"):
        with gr.Row():
            with gr.Column(scale=5):
                lfig = gr.Plot(label="실시간 3D")
            with gr.Column(scale=3):
                lcard = gr.HTML(); ltot = gr.HTML()
        timer = gr.Timer(0.7)
        timer.tick(live, [tol], [lfig, lcard, ltot])
    rl.click(reload, [], [info, tgt]).then(simulate, ins, [fig, crd])
    demo.load(reload, [], [info, tgt]).then(simulate, ins, [fig, crd])

if __name__ == "__main__":
    demo.launch(server_port=7861)
