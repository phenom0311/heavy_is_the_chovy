"""모든 모델을 이 폴더(models/, web_demo/) 안에 내려받는다. env.bat의 HF_HOME/TORCH_HOME 설정을 따른다."""
import os, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))
os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))

def step(name, fn):
    try:
        fn(); print(f"  [완료] {name}")
    except Exception as e:
        print(f"  [실패] {name}: {e}")

from huggingface_hub import snapshot_download
try:
    import torch; gpu = torch.cuda.is_available()
except Exception:
    gpu = False
moge_id = os.environ.get("MOGE_ID", "Ruicheng/moge-2-vitl-normal" if gpu else "Ruicheng/moge-2-vitb-normal")
step(f"MoGe-2 ({moge_id})", lambda: snapshot_download(moge_id))
step("SAM 2.1 hiera-small", lambda: snapshot_download("facebook/sam2.1-hiera-small"))

def get_mediapipe():
    import tarfile, io
    dst = ROOT / "web_demo" / "mediapipe"
    if (dst / "vision_bundle.mjs").exists():
        return
    url = "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.14.tgz"
    data = urllib.request.urlopen(url).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            if m.name == "package/vision_bundle.mjs" or m.name.startswith("package/wasm/"):
                out = dst / m.name[len("package/"):]
                out.parent.mkdir(parents=True, exist_ok=True)
                if m.isfile():
                    out.write_bytes(t.extractfile(m).read())
step("웹 데모 엔진(MediaPipe tasks-vision 0.10.14)", get_mediapipe)

face = ROOT / "web_demo" / "face_landmarker.task"
if not face.exists():
    step("웹 데모 얼굴 모델(face_landmarker.task)", lambda: urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", face))

l2cs = MODELS / "L2CSNet_gaze360.pkl"

def _read_safetensors(path):
    """safetensors 패키지 없이 읽기 (형식: 8바이트 헤더 길이 + JSON 헤더 + 원본 바이트)."""
    import json, struct, numpy as np, torch
    raw = Path(path).read_bytes(); n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n]); body = raw[8 + n:]
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "BF16": None}
    sd = {}
    for k, v in head.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        sd[k] = torch.from_numpy(np.frombuffer(body[a:b], dtype=dt[v["dtype"]]).reshape(v["shape"]).copy())
    return sd

def get_l2cs():
    """원본은 Google Drive 수동 다운로드라, Py-Feat가 Hugging Face에 다시 올린 같은 Gaze360 가중치를 받아 .pkl로 변환."""
    if l2cs.exists(): return
    import torch
    from huggingface_hub import hf_hub_download, list_repo_files
    from l2cs.utils import getArch
    repo = "py-feat/l2cs"
    fn = next(f for f in list_repo_files(repo) if f.endswith((".safetensors", ".pkl", ".pth", ".pt")))
    path = hf_hub_download(repo, fn)
    sd = _read_safetensors(path) if fn.endswith(".safetensors") else torch.load(path, map_location="cpu")
    model = getArch("ResNet50", 90)
    for pre in ["", "model.", "module.", "l2cs.", "net."]:
        cand = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        try:
            model.load_state_dict(cand, strict=True); torch.save(cand, l2cs); return
        except Exception:
            pass
    raise RuntimeError(f"가중치 이름이 맞지 않음(예: {list(sd)[:3]}). README의 Google Drive에서 수동으로 받아주세요")

step("L2CS 시선 가중치 (Gaze360, Hugging Face py-feat/l2cs에서 변환)", get_l2cs)
if not l2cs.exists():
    print("  [수동] https://github.com/Ahmednull/L2CS-Net README의 Google Drive에서 L2CSNet_gaze360.pkl 을 받아")
    print(f"         {l2cs} 에 넣어주세요.")
print("모델 위치:", MODELS)
