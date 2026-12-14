"""공간 스캔 결과(runtime/scene) → 웹 화면용 장면 파일 하나(web_demo/scene/booth_scene.json)

웹(booth_gaze_demo.html + booth-scene.js)이 이 파일을 자동으로 읽어
  - 구역(이름·3D 위치·크기·색)을 시선 판정 대상으로 쓰고
  - 3D 점지도와 구역 사진으로 '지금 보는 곳' 화면을 그린다.
실행: python web_scene.py ../runtime/scene ../../web_demo/scene/booth_scene.json
"""
from __future__ import annotations
import base64, io, json, sys
from pathlib import Path
import numpy as np


def _img_data_url(path, max_side=420):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def depth_mesh(st, booth=True, max_side=192):
    """기준 사진의 깊이 격자를 삼각형으로 연결한다. 전경 경계와 결측치는 건너뛴다."""
    height, width = st["pts"].shape[:2]
    step = max(1, int(np.ceil(max(height, width) / max_side)))
    rows = np.arange(0, height, step)
    cols = np.arange(0, width, step)
    y, x = np.meshgrid(rows, cols, indexing="ij")
    points = st["pts"][y, x].reshape(-1, 3)
    valid = st["valid"][y, x].ravel() & np.isfinite(points).all(1) & (points[:, 2] > 0)
    ids = np.arange(x.size).reshape(x.shape)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    triangles = np.vstack([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    triangles = triangles[valid[triangles].all(1)]
    depth = points[triangles, 2]
    triangles = triangles[np.ptp(depth, axis=1) <= .035 * depth.min(axis=1) + .015]
    if not len(triangles):
        return None
    used, remap = np.unique(triangles.flatten(), return_inverse=True)
    xyz = points[used]
    xyz = st["frame"].to_v(xyz) if booth else xyz * [100, -100, -100]
    uv = np.stack([(x.ravel()[used] + .5)/width, 1 - (y.ravel()[used] + .5)/height], 1)
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(st["img"]).save(buf, "JPEG", quality=92)

    def encode(values, dtype):
        return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode()
    return {"xyz": encode(xyz, "<f4"), "uv": encode(uv, "<f4"), "faces": encode(remap, "<u2"),
            "texture": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


def build(scene_dir, layout_objects, out_json, n_pts=55000, title=None, cams=None, stand=None, mesh=None):
    """layout_objects: [{name,x,y,d,w,h}] (배치 저장과 같은 값)"""
    sd = Path(scene_dir)
    zinfo = {z["name"]: z for z in json.loads((sd / "zones.json").read_text(encoding="utf-8"))["zones"]}
    zones = []
    for o in layout_objects:
        z = zinfo.get(o["name"], {})
        c = z.get("color", [88, 166, 255])
        zones.append({"name": o["name"], **({"kind": o["kind"]} if o.get("kind") else {}), **{k: round(float(o[k]), 1) for k in ("x", "y", "d", "w", "h")},
                      "yaw": round(float(o.get("yaw", 0.0)), 1),
                      "color": "#%02x%02x%02x" % tuple(c),
                      "img": _img_data_url(sd / z["image"]) if z.get("image") and (sd / z["image"]).exists() else None})
    pts = {"x": [], "y": [], "d": [], "c": []}
    if (sd / "points.npz").exists():
        d = np.load(sd / "points.npz"); V = d["v"].astype(np.float32); C = d["rgb"]
        keep = np.abs(V).max(1) < 480; V, C = V[keep], C[keep]
        if len(V) > n_pts:
            idx = np.random.default_rng(0).choice(len(V), n_pts, replace=False); V, C = V[idx], C[idx]
        pts = {"x": np.round(V[:, 0], 1).tolist(), "y": np.round(V[:, 1], 1).tolist(), "d": np.round(V[:, 2], 1).tolist(),
               "c": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in C]}
    out = Path(out_json); out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"title": title or "공간 스캔 결과", "units": "cm", "zones": zones, "points": pts}
    if mesh:
        payload["mesh"] = mesh
    if cams:
        payload["cams"] = cams
    if stand is not None:
        payload["stand"] = stand
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    idx = out.parent / "index.json"                           # 웹 화면의 '장면' 목록
    lst = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []
    lst = [x for x in lst if x["file"] != out.name] + [{"file": out.name, "title": title or "최근 스캔", "t": int(__import__("time").time())}]
    idx.write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    sd = Path(sys.argv[1])
    lay = json.loads(Path(sys.argv[3] if len(sys.argv) > 3 else sd.parent.parent / "booth_layout.json").read_text(encoding="utf-8"))["objects"]
    lay = [o for o in lay if not str(o["name"]).upper().startswith("CAM")]
    print(build(sd, lay, sys.argv[2]))
