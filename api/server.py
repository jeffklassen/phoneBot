from fastapi import FastAPI
from api.routes.twilio_webhooks import router as webhook_router
from api.routes.media_stream import router as media_router

app = FastAPI(title="PhoneBot")

app.include_router(webhook_router)
app.include_router(media_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
