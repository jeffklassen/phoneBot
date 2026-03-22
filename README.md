# PhoneBot

An AI assistant that makes phone calls on your behalf — scheduling appointments, gathering information, navigating hold music, and building a directory of useful numbers.

---

## What it does

- **Makes outbound calls** via Twilio to complete tasks you describe in plain English
- **Speaks naturally** using ElevenLabs voice synthesis
- **Understands hold** — detects silence and hold music, waits patiently, resumes when a human returns
- **Navigates IVR menus** by pressing keypad digits (DTMF)
- **Builds a phone directory** — saves numbers it discovers during calls for future use
- **Logs every call** — full transcript, outcome, extracted info, hold time

---

## Architecture

```
User (CLI)
    │
    │  "Call Dr. Smith at 555-1234 and schedule a checkup for Tuesday"
    ▼
task_parser.py  ──── Claude ────►  ParsedTask {goal, org, phone, constraints}
    │
    ▼
twilio_client.py  ──── Twilio REST API ────►  Outbound call initiated
    │
    │  (call connects)
    ▼
Twilio fetches TwiML ◄──── /webhooks/voice
    │  <Connect><Stream url="wss://our-server/ws/media-stream/{sid}"/>
    ▼
WebSocket opened ◄──── /ws/media-stream/{call_sid}
    │
    ├──► HoldDetector (runs concurrently on every audio frame)
    │       RMS silence + FFT spectral analysis
    │       State: ACTIVE → POSSIBLY_ON_HOLD → ON_HOLD → ACTIVE
    │
    ├──► Deepgram STT (real-time WebSocket, mulaw 8kHz)
    │       Transcribes human speech → text
    │
    ▼
ConversationEngine  ──── Claude (claude-sonnet-4-6) ────►  Structured JSON response
    │   {say, internal_note, actions[], confidence}
    │
    ├──── Actions dispatched (save number, extract info, hang up, DTMF)
    │
    ▼
ElevenLabs TTS (streaming, ulaw_8000 native output)
    │
    ▼
Audio sent back to Twilio WebSocket ────► played to human on the line
```

---

## Project Structure

```
phoneBot/
├── main.py                        # CLI entry point (typer)
├── requirements.txt
├── .env.example
│
├── config/
│   └── settings.py                # All config via pydantic-settings + .env
│
├── api/
│   ├── server.py                  # FastAPI app
│   └── routes/
│       ├── twilio_webhooks.py     # POST /webhooks/voice  POST /webhooks/call-status
│       └── media_stream.py        # WS  /ws/media-stream/{call_sid}
│
├── core/
│   ├── task_parser.py             # NL task → ParsedTask (Claude)
│   ├── conversation_engine.py     # Claude conversation loop + action dispatch
│   ├── audio_pipeline.py          # Async wiring: Twilio ↔ STT ↔ Claude ↔ TTS
│   └── call_manager.py            # Call lifecycle orchestrator
│
├── telephony/
│   ├── twilio_client.py           # Initiate call, send DTMF, hang up
│   └── twiml_builder.py           # TwiML XML: <Connect><Stream>
│
├── stt/
│   └── deepgram_client.py         # Deepgram real-time WebSocket STT
│
├── tts/
│   └── elevenlabs_client.py       # ElevenLabs streaming TTS → mulaw
│
├── hold_detection/
│   ├── detector.py                # Hold state machine
│   └── audio_analysis.py          # RMS energy + FFT spectral analysis
│
├── database/
│   ├── db.py                      # aiosqlite + schema init
│   ├── models.py                  # Dataclass models
│   └── phone_directory.py         # CRUD: orgs, phone_numbers, call_log
│
├── cli/
│   └── interface.py               # rich Live display during calls
│
└── data/
    └── phonebot.db                # SQLite (gitignored)
```

---

## Key Design Decisions

### Audio format throughout: 8kHz mulaw
Twilio Media Streams use 8kHz mulaw. ElevenLabs supports `output_format=ulaw_8000` natively, so no re-encoding is ever needed. Deepgram accepts raw mulaw with `encoding=mulaw&sample_rate=8000`.

### Hold detection: two-signal approach
1. **RMS energy** — if below threshold for 3s, declare silence/hold
2. **FFT spectral analysis** — hold music has characteristically high energy in the 200–3500 Hz band, stable over time, low variance. Both signals combined into a state machine with confirmation windows to avoid false triggers.

```
ACTIVE → POSSIBLY_ON_HOLD (3s) → ON_HOLD → POSSIBLY_RESUMED (0.5s) → ACTIVE
```

### Claude response format: structured JSON
Claude always responds with a JSON envelope, never free-form text:
```json
{
  "say": "text to speak aloud",
  "internal_note": "internal reasoning (not spoken)",
  "actions": [
    {"type": "task_complete", "outcome": "...", "summary": "..."},
    {"type": "add_phone_number", "org": "...", "number": "...", "label": "..."},
    {"type": "extract_info", "key": "appointment_date", "value": "Tuesday March 24"},
    {"type": "dtmf", "digits": "2"},
    {"type": "hang_up"}
  ],
  "confidence": 0.95
}
```

### Barge-in (interrupt)
When new inbound speech is detected while the bot is speaking, the pipeline immediately cancels the ElevenLabs stream and sends a `{"event":"clear"}` to Twilio, then processes the new transcript.

### Context window management
The conversation engine keeps the last 20 message turns. When approaching the limit, older turns are summarized via a mini Claude call and replaced with a single summary message, preventing context overflow on long calls.

---

## Database Schema

```sql
organizations    (id, name, name_lower, category, notes, created_at, updated_at)
phone_numbers    (id, org_id, number, label, is_primary, last_called_at, call_success, notes, created_at)
call_log         (id, call_sid, org_id, phone_number_id, task, status, outcome, summary, transcript, started_at, ended_at, hold_duration_s)
extracted_info   (id, call_log_id, key, value, created_at)
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
```
Edit `.env` and fill in:

| Variable | Where to get it |
|---|---|
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | [twilio.com/console](https://www.twilio.com/console) |
| `TWILIO_PHONE_NUMBER` | Buy a number in Twilio console |
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `ELEVENLABS_API_KEY` | [elevenlabs.io](https://elevenlabs.io) |
| `DEEPGRAM_API_KEY` | [console.deepgram.com](https://console.deepgram.com) |
| `PUBLIC_BASE_URL` | Your public HTTPS URL (see below) |

### 3. Expose your server (development)
Twilio requires a public HTTPS URL to send webhooks and open WebSockets.
```bash
ngrok http 8000
# Copy the https://... URL into PUBLIC_BASE_URL in .env
```

For production, deploy behind nginx + Let's Encrypt or use a cloud host.

---

## Usage

```bash
# Make a call
python main.py call "Call Dr. Smith's office at +15551234567 and schedule a checkup for Tuesday afternoon"

# Look up a number in the directory
python main.py lookup "Dr. Smith"

# Add a number manually
python main.py add-number "Dr. Smith's Office" "+15551234567" --label appointments --category medical

# List all directory entries
python main.py directory

# View recent call history
python main.py history --last 10

# Start the webhook server without making a call
python main.py serve
```

### Live call display
```
╭─ PhoneBot ────────────────────────────────────────────────────────╮
│ Task:   Schedule checkup at Dr. Smith — (555) 123-4567            │
│ Status: IN CALL    Duration: 02:14    Hold: 00:45                 │
│                                                                    │
│ THEM: Thank you for holding, how can I help you?                  │
│ BOT:  Hi, I'm calling to schedule a checkup appointment.          │
│ THEM: Sure, what dates work for you?                              │
│ BOT:  Next Tuesday afternoon if possible.                         │
│                                                                    │
│ [HOLD DETECTED — waiting...]                                       │
│ [HOLD ENDED after 45s]                                             │
╰────────────────────────────────────────────────────────────────────╯
```

---

## Tech Stack

| Component | Technology |
|---|---|
| VoIP / Calling | [Twilio](https://www.twilio.com) — REST API + Media Streams |
| AI Brain | [Claude](https://www.anthropic.com) (`claude-sonnet-4-6`) |
| Text-to-Speech | [ElevenLabs](https://elevenlabs.io) — streaming, `ulaw_8000` |
| Speech-to-Text | [Deepgram](https://deepgram.com) — `nova-2-phonecall` model |
| Database | SQLite via `aiosqlite` |
| Web Server | FastAPI + Uvicorn |
| CLI | typer + rich |
| Audio Analysis | numpy (FFT for hold detection) |
