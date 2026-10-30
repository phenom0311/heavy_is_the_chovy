"""연결된 카메라 찾기: 번호 0~5를 방식별로 열어 보고, 영상이 나오면 사진을 runtime/cam_probe_번호.jpg로 저장.
실행: find_cameras.bat (다른 앱이 카메라를 쓰고 있으면 안 열림 → Zoom·카메라 앱·브라우저 데모 탭 끄기)"""
import sys, time
from pathlib import Path
import cv2
OUT = Path(__file__).resolve().parents[1] / "runtime"; OUT.mkdir(exist_ok=True)
backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" else [("기본", cv2.CAP_ANY)]
found = []
for idx in range(6):
    for bname, be in backends:
        cap = cv2.VideoCapture(idx, be)
        if not cap.isOpened():
            cap.release(); continue
        f = None
        for _ in range(30):
            ok, f = cap.read()
            if ok and f is not None and f.mean() > 2: break
            time.sleep(0.05)
        cap.release()
        if f is None:
            print(f"  카메라 {idx} ({bname}): 열리지만 영상 없음"); continue
        bright = f.mean()
        path = OUT / f"cam_probe_{idx}.jpg"; cv2.imwrite(str(path), f)
        print(f"  카메라 {idx} ({bname}): {f.shape[1]}x{f.shape[0]}, 밝기 {bright:.0f}" + ("  ← 검은 화면(가림막/사용 중?)" if bright <= 2 else "  OK") + f"  사진: {path.name}")
        if bright > 2: found.append(idx); break
print("\n영상이 나오는 카메라 번호:", found if found else "없음")
if found:
    print("예) 노트북+웹캠:  run_gaze_multi.bat --cams " + ",".join(map(str, found[:2])))
print("runtime 폴더의 cam_probe_*.jpg를 열어 어느 번호가 노트북/웹캠인지 확인하세요.")
