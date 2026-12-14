"""Bound the lifetime and GPU residency of web multiview inference.

The web server passes only files in the current request's temporary directory.
A child process lets the server abandon a stalled CUDA call and release its VRAM.
"""
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


class SingleView(RuntimeError):
    """A recoverable reason to use the existing reference photo."""


STAGES = {
    "startup": "다중 시점 복원 준비",
    "model": "VGGT 모델 불러오는 중",
    "match": "화면 사이 대응점 찾는 중",
    "depth": "카메라 위치와 깊이 계산 중",
    "compare": "세로 영상의 방향별 정합 오차 비교 중",
    "points": "여러 화면의 3D 점 합치는 중",
}


def view_limit(free_bytes, total_bytes, compact):
    """Keep space for Windows, the display, CUDA work buffers and other apps."""
    gib = 1024 ** 3
    available = min(free_bytes, total_bytes) / gib
    if not compact:
        return 3 if available >= 8 else 1
    if available < 4.5:
        return 1
    if available < 5:
        return 2
    if available < 5.5:
        return 4
    return 8


def choose_views(paths, limit):
    # select_views already placed the preferred frame first. Sample across
    # the remaining view range instead of just keeping the first few frames.
    if len(paths) <= limit:
        return list(paths)
    indices = np.linspace(1, len(paths)-1, num=limit-1).round().astype(int)
    return [paths[0], *(paths[i] for i in indices)]


def gpu_memory():
    import torch
    if not torch.cuda.is_available():
        return 0, 0
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    # Windows CUDA contexts may report a different budget from physical VRAM.
    try:
        free = min(free, total - torch.cuda.device_memory_used())
    except (AttributeError, RuntimeError, ImportError, OSError):
        pass
    return free, total


def gpu_budget():
    import torch
    free, total = gpu_memory()
    compact = bool(total) and torch.cuda.is_bf16_supported()
    return view_limit(free, total, compact), compact


def supervise(proc, stage_file, report, quick, *, timeout=120, stall=75):
    started = advanced = time.monotonic()
    current = "startup"
    try:
        report(current)
        while proc.poll() is None:
            if quick.is_set():
                raise SingleView("빠른 복원 선택")
            now = time.monotonic()
            try:
                stage = stage_file.read_text(encoding="ascii")
            except OSError:
                stage = ""
            if stage in STAGES and stage != current:
                current, advanced = stage, now
                report(current)
            if now-started >= timeout or now-advanced >= stall:
                raise SingleView("다중 시점 복원 시간 초과")
            quick.wait(.2)
        if proc.returncode == 2:
            raise SingleView("GPU 메모리 부족")
        if proc.returncode:
            raise SingleView("다중 시점 정합 실패")
    finally:
        if proc.poll() is None:
            # On Windows the venv launcher can have a second, GPU-owning
            # interpreter. Stop only this worker's process tree.
            if sys.platform == "win32":
                try:
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)


def reconstruct(paths, folder, max_side, compact, report, quick):
    if quick.is_set():
        raise SingleView("빠른 복원 선택")
    output = folder / "reconstruction.npz"
    stage = folder / "stage.txt"
    cmd = [sys.executable, str(Path(__file__).resolve()), str(output), str(max_side),
           str(int(compact)), *map(str, paths)]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    supervise(proc, stage, report, quick)
    with np.load(output, allow_pickle=False) as result:
        return {key: result[key] for key in result.files}


def _main():
    import torch
    import multiview_recon as mv
    output = Path(sys.argv[1])
    stage = output.with_name("stage.txt")

    def report(name):
        stage.write_text(name, encoding="ascii")

    try:
        # Recheck at process start. Another app can start between frame
        # selection and model load. Limit PyTorch before Windows starts paging.
        free, total = gpu_memory()
        headroom = 640 * 1024**2
        if free <= headroom:
            return 2
        torch.cuda.set_per_process_memory_fraction((free - headroom) / total)
        with torch.inference_mode():
            result = mv.reconstruct(sys.argv[4:], device="cuda", max_side=int(sys.argv[2]),
                                    compact=bool(int(sys.argv[3])), progress=report)
            if not result["valid"].any():
                raise ValueError("No usable points")
            np.savez(output, **result)
            print(f"[scan] VGGT {len(sys.argv)-4} views, peak reserved "
                  f"{torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
    except torch.cuda.OutOfMemoryError:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
