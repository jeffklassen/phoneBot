from twilio.rest import Client
from config.settings import settings


def _client() -> Client:
    return Client(settings.twilio_account_sid, settings.twilio_auth_token)


def initiate_call(to: str, twiml_url: str, status_callback_url: str) -> str:
    """Initiate an outbound call. Returns the Call SID."""
    call = _client().calls.create(
        to=to,
        from_=settings.twilio_phone_number,
        url=twiml_url,
        status_callback=status_callback_url,
        status_callback_method="POST",
        status_callback_event=["initiated", "ringing", "answered", "completed"],
    )
    return call.sid


def send_dtmf(call_sid: str, digits: str):
    """Send DTMF tones mid-call."""
    _client().calls(call_sid).update(
        twiml=f"<Response><Play digits='{digits}'/></Response>"
    )


def hang_up(call_sid: str):
    """Hang up an active call."""
    _client().calls(call_sid).update(status="completed")
