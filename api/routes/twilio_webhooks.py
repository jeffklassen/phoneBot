from fastapi import APIRouter, Request, Form
from fastapi.responses import Response

from telephony.twiml_builder import build_stream_twiml
from core.call_manager import call_registry

router = APIRouter()


@router.post("/webhooks/voice")
async def voice_webhook(request: Request, CallSid: str = Form(...)):
    """Twilio calls this when the outbound call connects. Return TwiML to open Media Stream."""
    twiml = build_stream_twiml(CallSid)
    return Response(content=twiml, media_type="application/xml")


@router.post("/webhooks/call-status")
async def call_status_webhook(
    CallSid: str = Form(...),
    CallStatus: str = Form(...),
    CallDuration: str = Form(None),
):
    """Twilio calls this on call state changes."""
    manager = call_registry.get(CallSid)
    if manager:
        await manager.on_call_status_change(CallStatus, int(CallDuration or 0))
    return Response(content="", status_code=204)
