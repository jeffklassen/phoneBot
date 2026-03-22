from config.settings import settings


def build_stream_twiml(call_sid: str) -> str:
    """Return TwiML that opens a Media Stream WebSocket back to our server."""
    ws_url = settings.public_base_url.replace("http://", "ws://").replace("https://", "wss://")
    ws_url = f"{ws_url}/ws/media-stream/{call_sid}"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="{ws_url}">
            <Parameter name="call_sid" value="{call_sid}"/>
        </Stream>
    </Connect>
</Response>"""
