"""저장된 게시판 조각을 겹쳐 놓고 실제 종이 외곽을 카메라 기준 좌표로 옮긴다."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np


# 기존 장면의 인접한 이미지에서 중복 부분을 정합한 (왼쪽 위치, 위쪽 잘라낼 행).
# 사각형은 완성 이미지 좌상단 기준 (left, top, right, bottom)이다.
# 촬영 시 지정한 번호만 대상으로 사용한다. 그 외 게시물도 배경에는 모두 남긴다.
BOARDS = {
    "board2z.json": (
        [(0, 0), (233, 3), (475, 6)],
        {"1": (94, 78, 182, 201), "2": (587, 135, 650, 218)},
    ),
    "board4z.json": (
        [(0, 0), (119, 2), (216, 3), (317, 3), (432, 4)],
        {"1": (4, 78, 135, 258), "2": (136, 76, 225, 204),
         "3": (327, 78, 434, 232), "4": (456, 72, 582, 257)},
    ),
}


def _url(image):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("게시판 이미지를 만들 수 없습니다.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def load_scene(path: Path):
    scene = json.loads(path.read_text(encoding="utf-8"))
    if path.name not in BOARDS:
        return scene

    offsets, boxes = BOARDS[path.name]
    pieces = scene["zones"]
    images = [cv2.imdecode(np.frombuffer(base64.b64decode(z["img"].split(",")[1]), np.uint8),
                           cv2.IMREAD_COLOR) for z in pieces]
    height = min(im.shape[0] - top for (_, top), im in zip(offsets, images, strict=True))
    width = offsets[-1][0] + images[-1].shape[1]
    board = np.empty((height, width, 3), dtype=np.uint8)
    for (left, top), im in zip(offsets, images):
        board[:, left:left + im.shape[1]] = im[top:top + height]

    # 중앙 조각과 기존 구역 중심들로 가로 배율을 최소제곱 추정한다.
    # 이 두 장면은 단일 평면으로 저장됐다. y는 이미지 아래쪽이 음수다.
    mid = len(pieces) // 2
    anchor = pieces[mid]
    centers = np.array([x + im.shape[1] / 2 for (x, _), im in zip(offsets, images)])
    dx = centers - centers[mid]
    sx = float(dx @ np.array([p["x"] - anchor["x"] for p in pieces]) / (dx @ dx))
    sy = anchor["h"] / images[mid].shape[0]
    x0 = anchor["x"] - centers[mid] * sx
    y0 = anchor["y"] + anchor["h"] / 2 - offsets[mid][1] * sy

    def plane(left, top, right, bottom):
        return dict(x=x0 + sx * (left + right) / 2, y=y0 - sy * (top + bottom) / 2,
                    d=anchor["d"], w=(right - left) * sx, h=(bottom - top) * sy,
                    img=_url(board[top:bottom, left:right]))

    scene["board"] = plane(0, 0, width, height)
    scene["zones"] = [dict(name=p["name"], color=p["color"], **plane(*boxes[p["name"]]))
                      for p in pieces if p["name"] in boxes]
    return scene
