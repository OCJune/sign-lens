"""좌표 전용 촬영 통로(/ws/record).

스마트폰이 보낸 JPEG 프레임을 메모리에서만 디코딩해 좌표를 뽑고 바로 버린다.
저장하는 것은 좌표 npz뿐이다(영상, 프레임 이미지 저장 없음).

메시지(스마트폰 → 서버)
  {"type": "record_start", "word": "충전", "speaker": "s01", "is_question": false, "mirrored": true}
  바이너리: JPEG 프레임 1장
  {"type": "record_stop"}   저장하고 {"type": "saved", ...}로 답한다
  {"type": "record_cancel"} 저장하지 않고 버린다
서버 → 스마트폰
  {"type": "recording", "frames": n, "hands": bool}  (5프레임마다)
  {"type": "saved", "file": "충전/s01_01.npz", "frames": n, "hand_frames": n, "pose_frames": n, "face_frames": n}
  {"type": "error", "message": "..."}
"""
from __future__ import annotations

import asyncio
import json

from fastapi import WebSocket

_extractor = None
_extractor_lock = asyncio.Lock()
_active = False  # 한 번에 한 촬영만 받는다


def get_extractor():
    """LandmarkExtractor를 처음 쓸 때 만든다. 테스트에서는 이 함수를 바꿔 끼운다."""
    global _extractor
    if _extractor is None:
        from model.landmarks import LandmarkExtractor

        _extractor = LandmarkExtractor()
    return _extractor


def _process(data: bytes):
    from model.capture_store import decode_jpeg

    frame = decode_jpeg(data)  # 메모리 배열. 함수가 끝나면 버려진다
    return get_extractor().extract(frame)


async def record_session(ws: WebSocket) -> None:
    global _active
    from model.capture_store import CaptureRecorder

    recorder = None
    owns = False
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                if recorder is None:
                    continue
                try:
                    async with _extractor_lock:
                        lm = await asyncio.to_thread(_process, message["bytes"])
                    recorder.add(lm)
                except (FileNotFoundError, ValueError) as e:
                    text = "모델 파일이 없어요. models/ 폴더를 확인해 주세요" if isinstance(e, FileNotFoundError) else str(e)
                    await ws.send_json({"type": "error", "message": text})
                    recorder = None
                    if owns:
                        owns = _active = False
                except Exception:
                    # 깨진 프레임 한 장 때문에 촬영이 멈추지 않게 건너뛴다
                    continue
                else:
                    n = len(recorder)
                    if n % 5 == 0:
                        hands = lm.left_hand_detected or lm.right_hand_detected
                        await ws.send_json({"type": "recording", "frames": n, "hands": hands})
                continue

            try:
                data = json.loads(message.get("text") or "")
            except json.JSONDecodeError:
                continue
            kind = data.get("type") if isinstance(data, dict) else None
            if kind == "record_start":
                if _active and not owns:
                    await ws.send_json({"type": "error", "message": "다른 기기가 촬영 중이에요"})
                    continue
                try:
                    recorder = CaptureRecorder(
                        word=data.get("word"),
                        speaker=data.get("speaker"),
                        is_question=bool(data.get("is_question")),
                        mirrored=bool(data.get("mirrored")),
                        sentence_type=data.get("sentence_type") or "declarative",
                    )
                except ValueError as e:
                    recorder = None
                    await ws.send_json({"type": "error", "message": str(e)})
                    continue
                _active = owns = True
            elif kind == "record_stop":
                if recorder is None:
                    await ws.send_json({"type": "error", "message": "촬영을 먼저 시작해 주세요"})
                    continue
                rec, recorder = recorder, None
                owns, _active = False, False
                try:
                    path = await asyncio.to_thread(rec.save)
                except ValueError as e:
                    await ws.send_json({"type": "error", "message": str(e)})
                    continue
                await ws.send_json({"type": "saved", "file": f"{rec.word}/{path.name}", **rec.summary()})
            elif kind == "record_cancel":
                recorder = None
                if owns:
                    owns, _active = False, False
    finally:
        # 연결이 끊기면 저장하지 않고 버린다
        if owns:
            _active = False
