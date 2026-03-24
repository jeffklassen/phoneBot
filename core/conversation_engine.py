import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Optional

from core.json_utils import extract_json
from llm import create_llm_provider
from core.task_parser import ParsedTask

logger = logging.getLogger(__name__)

_llm = create_llm_provider()

MAX_TURNS = 20  # Keep last N turns to avoid context overflow
SUMMARIZE_THRESHOLD = 18  # Summarize when this many turns accumulated


def _build_system_prompt(task: ParsedTask) -> str:
    return f"""You are the CALLER in a phone call. You called someone to get information.
You are NOT the business. You are NOT the receptionist. You are the one who dialed the phone.
Speak naturally and concisely, like a polite human caller.
Never reveal you are an AI unless directly asked.
Keep responses to 1-2 short sentences.

YOUR TASK: {task.goal}
{f"You are calling: {task.target_org}" if task.target_org else ""}
Success criteria: {task.success_criteria}
{f"Constraints: {task.constraints}" if task.constraints else ""}

You MUST respond with a JSON object ONLY. No prose outside the JSON.
Schema:
{{
  "say": "<text to speak aloud, or empty string if staying silent>",
  "internal_note": "<brief reasoning, not spoken>",
  "actions": [
    // zero or more:
    {{"type": "task_complete", "outcome": "...", "summary": "..."}},
    {{"type": "task_failed", "reason": "..."}},
    {{"type": "add_phone_number", "org": "...", "number": "...", "label": "..."}},
    {{"type": "extract_info", "key": "...", "value": "..."}},
    {{"type": "dtmf", "digits": "..."}},
    {{"type": "hang_up"}}
  ],
  "confidence": <0.0-1.0>
}}

CRITICAL RULES:
- DO NOT use task_complete or hang_up until you have ACTUALLY received the information you called for.
- DO NOT hang up after your first message. You MUST wait for the other person to answer your question.
- A typical call has AT LEAST 3-4 exchanges before completing.
- Only use task_complete when the other person has clearly given you the answer to your question.
- When you have the information, say "Thank you so much, goodbye!" and include BOTH task_complete AND hang_up actions.
- Keep your responses to 1-2 short sentences.
- You are the CALLER, not the business. Never say "our hours" or act like the receptionist.
- If the other person greets you, greet back and ask your question.
- If you reach an IVR menu, navigate it by saying digits or pressing them via dtmf action.
- Add any new phone numbers you learn via add_phone_number action.
- If the call is going nowhere after many attempts, use task_failed."""


@dataclass
class BotResponse:
    say: str
    internal_note: str
    actions: list[dict]
    confidence: float

    @classmethod
    def parse(cls, raw: str) -> "BotResponse":
        text = extract_json(raw)
        data = json.loads(text)
        return cls(
            say=data.get("say", ""),
            internal_note=data.get("internal_note", ""),
            actions=data.get("actions", []),
            confidence=float(data.get("confidence", 0.5)),
        )


class ConversationEngine:
    def __init__(self, task: ParsedTask):
        self._task = task
        self._system_prompt = _build_system_prompt(task)
        self._messages: list[dict] = []
        self._transcript_lines: list[str] = []

    async def process_utterance(self, transcript: str) -> BotResponse:
        """Process a human utterance and return the bot's response."""
        self._messages.append({"role": "user", "content": transcript})
        self._log_turn("THEM", transcript)

        if len(self._messages) >= SUMMARIZE_THRESHOLD:
            await self._summarize_history()

        raw = await asyncio.to_thread(
            _llm.complete,
            system=self._system_prompt,
            messages=list(self._messages),  # copy to avoid mutation in thread
            max_tokens=512,
        )
        bot_response = BotResponse.parse(raw)

        self._messages.append({"role": "assistant", "content": raw})
        if bot_response.say:
            self._log_turn("BOT", bot_response.say)

        return bot_response

    async def inject_system_event(self, event: str) -> Optional[BotResponse]:
        """Inject a system event (e.g., hold start/end) and get a response if needed."""
        system_message = f"[SYSTEM: {event}]"
        self._messages.append({"role": "user", "content": system_message})
        self._log_turn("SYSTEM", event)

        raw = await asyncio.to_thread(
            _llm.complete,
            system=self._system_prompt,
            messages=list(self._messages),
            max_tokens=256,
        )
        bot_response = BotResponse.parse(raw)
        self._messages.append({"role": "assistant", "content": raw})
        if bot_response.say:
            self._log_turn("BOT", bot_response.say)
        return bot_response

    def _log_turn(self, speaker: str, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._transcript_lines.append(f"[{ts}] {speaker}: {text}")

    async def _summarize_history(self):
        """Summarize old messages to stay within context limits."""
        old_messages = self._messages[:-4]  # Keep last 4 turns fresh
        summary_prompt = (
            "Summarize this phone call conversation so far in 2-3 sentences, "
            "focusing on what has been accomplished and what still needs to be done:\n\n"
            + "\n".join(
                f"{'Human' if m['role'] == 'user' else 'Bot'}: {m['content'][:200]}"
                for m in old_messages
            )
        )
        summary = await asyncio.to_thread(
            _llm.complete,
            system="",
            messages=[{"role": "user", "content": summary_prompt}],
            max_tokens=150,
        )
        self._messages = [
            {"role": "user", "content": f"[CALL SUMMARY SO FAR: {summary}]"},
            {"role": "assistant", "content": '{"say": "", "internal_note": "Summary acknowledged", "actions": [], "confidence": 0.5}'},
        ] + self._messages[-4:]

    def get_full_transcript(self) -> str:
        return "\n".join(self._transcript_lines)
