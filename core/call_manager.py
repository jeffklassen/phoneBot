import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Optional

from core.conversation_engine import ConversationEngine
from core.task_parser import ParsedTask
from database import phone_directory
from telephony import twilio_client

logger = logging.getLogger(__name__)

# Global registry: call_sid → CallManager instance
call_registry: dict[str, "CallManager"] = {}


class CallManager:
    """Orchestrates the full lifecycle of a single phone call."""

    def __init__(self, call_sid: str, task: ParsedTask, call_log_id: int):
        self.call_sid = call_sid
        self.task = task
        self.call_log_id = call_log_id
        self.engine = ConversationEngine(task)
        self.status: str = "initiated"
        self.outcome: Optional[str] = None
        self.summary: Optional[str] = None
        self.hold_duration_total: float = 0.0
        self._started_at = time.monotonic()
        self._done_event = asyncio.Event()
        self._pipeline = None  # Set by media_stream route

    def attach_pipeline(self, pipeline):
        self._pipeline = pipeline

    async def on_call_status_change(self, status: str, duration_s: int = 0):
        self.status = status
        logger.info("Call %s status: %s", self.call_sid, status)
        if status in ("completed", "busy", "no-answer", "failed", "canceled"):
            await self.finalize(status)

    async def on_action(self, action: dict):
        action_type = action.get("type")

        if action_type == "task_complete":
            self.outcome = action.get("outcome", "completed")
            self.summary = action.get("summary", "")
            logger.info("Task complete: %s", self.outcome)

        elif action_type == "task_failed":
            self.outcome = "failed"
            self.summary = action.get("reason", "Task could not be completed")

        elif action_type == "hang_up":
            twilio_client.hang_up(self.call_sid)

        elif action_type == "dtmf":
            # TODO: DTMF via calls.update() kills the media stream.
            # Need to implement DTMF over the WebSocket instead.
            logger.warning("DTMF requested but disabled (digits=%s)", action.get("digits", ""))

        elif action_type == "add_phone_number":
            try:
                await phone_directory.add_entry(
                    org_name=action.get("org", "Unknown"),
                    number=action.get("number", ""),
                    label=action.get("label", "main"),
                )
                logger.info("Saved phone number: %s → %s", action.get("org"), action.get("number"))
            except Exception as e:
                logger.warning("Failed to save phone number: %s", e)

        elif action_type == "extract_info":
            try:
                await phone_directory.save_extracted_info(
                    self.call_log_id,
                    key=action.get("key", ""),
                    value=action.get("value", ""),
                )
            except Exception as e:
                logger.warning("Failed to save extracted info: %s", e)

    async def finalize(self, final_status: str):
        if self._pipeline:
            await self._pipeline.stop()

        transcript = self.engine.get_full_transcript()
        await phone_directory.update_call_log(
            self.call_sid,
            status=final_status,
            outcome=self.outcome or final_status,
            summary=self.summary or "",
            transcript=transcript,
            hold_duration_s=int(self.hold_duration_total),
            ended_at="CURRENT_TIMESTAMP",
        )

        # Save transcript to timestamped file
        self._save_transcript_file(transcript, final_status)

        call_registry.pop(self.call_sid, None)
        self._done_event.set()

    def _save_transcript_file(self, transcript: str, status: str):
        """Save the full transcript to a timestamped text file."""
        transcript_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "transcripts")
        os.makedirs(transcript_dir, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{ts}_{self.call_sid[:12]}.txt"
        filepath = os.path.join(transcript_dir, filename)

        header = (
            f"Call Transcript\n"
            f"{'=' * 50}\n"
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Call SID: {self.call_sid}\n"
            f"Task: {self.task.raw_task}\n"
            f"Goal: {self.task.goal}\n"
            f"Status: {status}\n"
            f"Outcome: {self.outcome or 'N/A'}\n"
            f"Summary: {self.summary or 'N/A'}\n"
            f"{'=' * 50}\n\n"
        )

        with open(filepath, "w") as f:
            f.write(header + transcript)

        logger.info("Transcript saved to %s", filepath)

    async def wait_until_done(self, timeout_s: float = None):
        await asyncio.wait_for(self._done_event.wait(), timeout=timeout_s)

    def get_result(self) -> dict:
        return {
            "call_sid": self.call_sid,
            "status": self.status,
            "outcome": self.outcome,
            "summary": self.summary,
            "hold_duration_s": int(self.hold_duration_total),
            "transcript": self.engine.get_full_transcript(),
        }
