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
if l2cs.exists():
    print("  [완료] L2CS 가중치 있음")
else:
    print("  [수동] L2CS 가중치: https://github.com/Ahmednull/L2CS-Net 의 README에 있는 Google Drive 링크에서")
    print(f"         L2CSNet_gaze360.pkl 을 받아 {l2cs} 에 넣어주세요.")
print("모델 위치:", MODELS)
