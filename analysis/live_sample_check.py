"""로컬 EyeView 서버의 실제 속도 입력과 웹소켓 수신을 측정한다. 원본은 저장하지 않는다."""
import asyncio
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np
from websockets import connect


async def check(file, assist=True):
    url = f"ws://127.0.0.1:8000/ws/gaze/sample/{file}?tol=0&side_assist={str(assist).lower()}"
    frames = []
    arrived = []
    async with connect(url, open_timeout=30, ping_timeout=60) as ws:
        start = json.loads(await asyncio.wait_for(ws.recv(), 180))
        if not start.get("start"):
            raise RuntimeError(start)
        async for packet in ws:
            arrived.append(time.perf_counter())
            msg = json.loads(packet)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            if msg.get("done"):
                break
            frames.append(msg)
    assert frames and msg.get("done")
    assert len(frames) == msg["processed"] == start["total"] - msg["dropped"]
    assert all(a["frame"] < b["frame"] for a, b in zip(frames, frames[1:]))
    assert all("preview" not in f for f in frames)
    ids = sorted({p["id"] for f in frames for p in f["people"] if p["visible"]})
    sequence = []
    for target, run in groupby(frames, lambda f: next(
            (p["looking_at"] for p in f["people"] if p["visible"]), None)):
        segment = list(run)
        if target and (segment[-1]["frame"] + 1 - segment[0]["frame"]) / start["source_fps"] >= .3:
            if sequence[-1:] != [target]:
                sequence.append(target)
    print(file, json.dumps({**msg, "total": start["total"], "ids": ids, "stable": sequence,
          "receive_fps": round((len(frames)-1) / max(.001, arrived[-2]-arrived[0]), 1),
          "lag_p95_ms": round(float(np.percentile([f["lag_ms"] for f in frames], 95)), 1),
          "totals": frames[-1]["totals"]}, ensure_ascii=False))
    return frames


async def main():
    index = Path(__file__).resolve().parents[1] / "web" / "samples" / "index.json"
    for sample in json.loads(index.read_text(encoding="utf-8")):
        await check(sample["file"])


if __name__ == "__main__":
    asyncio.run(main())
