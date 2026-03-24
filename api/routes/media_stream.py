import asyncio
import base64
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from core.audio_pipeline import AudioPipeline
from core.call_manager import call_registry

logger = logging.getLogger(__name__)

router = APIRouter()


@router.websocket("/ws/media-stream/{call_sid}")
async def media_stream(websocket: WebSocket, call_sid: str):
    await websocket.accept()
    logger.info("Media stream connected for call %s", call_sid)

    stream_sid: str | None = None
    manager = call_registry.get(call_sid)

    if not manager:
        logger.warning("No CallManager found for %s — closing WebSocket", call_sid)
        await websocket.close()
        return

    async def send_audio(b64_chunk: str):
        if stream_sid:
            await websocket.send_text(json.dumps({
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": b64_chunk},
            }))

    async def send_clear():
        if stream_sid:
            await websocket.send_text(json.dumps({"event": "clear", "streamSid": stream_sid}))

    pipeline = AudioPipeline(
        conversation_engine=manager.engine,
        send_audio_to_twilio=send_audio,
        send_clear_to_twilio=send_clear,
        on_action=manager.on_action,
        stream_sid=call_sid,
    )
    manager.attach_pipeline(pipeline)
    await pipeline.start()

    try:
        async for raw_message in websocket.iter_text():
            msg = json.loads(raw_message)
            event = msg.get("event")

            if event == "start":
                stream_sid = msg.get("start", {}).get("streamSid")
                logger.info("Stream started: %s", stream_sid)
                # Bot speaks first
                asyncio.create_task(pipeline.send_opening_greeting())

            elif event == "media":
                mulaw_b64 = msg.get("media", {}).get("payload", "")
                mulaw_bytes = base64.b64decode(mulaw_b64)
                pipeline.receive_audio(mulaw_bytes)

            elif event == "stop":
                logger.info("Stream stopped for call %s", call_sid)
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for call %s", call_sid)
    finally:
        await pipeline.stop()
