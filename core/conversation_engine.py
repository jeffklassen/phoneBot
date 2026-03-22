import json
import logging
from dataclasses import dataclass, field
from typing import Optional

import anthropic

from config.settings import settings
from core.task_parser import ParsedTask

logger = logging.getLogger(__name__)

_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

MAX_TURNS = 20  # Keep last N turns to avoid context overflow
SUMMARIZE_THRESHOLD = 18  # Summarize when this many turns accumulated


def _build_system_prompt(task: ParsedTask) -> str:
    return f"""You are PhoneBot, an AI assistant making a phone call on behalf of a user.
You speak naturally and concisely, like a polite human caller.
Never reveal you are an AI unless directly and explicitly asked.
Keep responses short — phone calls are not the place for long explanations.

YOUR TASK: {task.goal}
Target organization: {task.target_org or "Unknown"}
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

Guidelines:
- If you reach an IVR menu, navigate it by saying digits or pressing them via dtmf action.
- If told to hold, stay silent. You will be told when the hold ends.
- Add any new phone numbers you learn via add_phone_number action.
- When task is done, include task_complete and hang_up actions.
- If the call is going nowhere after many attempts, use task_failed."""


@dataclass
class BotResponse:
    say: str
    internal_note: str
    actions: list[dict]
    confidence: float

    @classmethod
    def parse(cls, raw: str) -> "BotResponse":
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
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
        self._transcript_lines.append(f"THEM: {transcript}")

        if len(self._messages) >= SUMMARIZE_THRESHOLD:
            await self._summarize_history()

        response = _client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            system=self._system_prompt,
            messages=self._messages,
        )
        raw = response.content[0].text
        bot_response = BotResponse.parse(raw)

        self._messages.append({"role": "assistant", "content": raw})
        if bot_response.say:
            self._transcript_lines.append(f"BOT: {bot_response.say}")

        return bot_response

    async def inject_system_event(self, event: str) -> Optional[BotResponse]:
        """Inject a system event (e.g., hold start/end) and get a response if needed."""
        system_message = f"[SYSTEM: {event}]"
        self._messages.append({"role": "user", "content": system_message})

        response = _client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=256,
            system=self._system_prompt,
            messages=self._messages,
        )
        raw = response.content[0].text
        bot_response = BotResponse.parse(raw)
        self._messages.append({"role": "assistant", "content": raw})
        return bot_response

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
        summary_response = _client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=150,
            messages=[{"role": "user", "content": summary_prompt}],
        )
        summary = summary_response.content[0].text
        self._messages = [
            {"role": "user", "content": f"[CALL SUMMARY SO FAR: {summary}]"},
            {"role": "assistant", "content": '{"say": "", "internal_note": "Summary acknowledged", "actions": [], "confidence": 0.5}'},
        ] + self._messages[-4:]

    def get_full_transcript(self) -> str:
        return "\n".join(self._transcript_lines)
