import asyncio
import base64
import logging
import os
import wave
from datetime import datetime
from typing import Callable, Awaitable

from core.audio_convert import mulaw_to_pcm16
from core.conversation_engine import ConversationEngine
from stt import create_stt_provider
from tts import create_tts_streamer

logger = logging.getLogger(__name__)


class AudioPipeline:
    """
    Wires together the real-time audio components as a turn-based conversation:

    1. Bot speaks (TTS) → audio goes to Twilio, inbound audio is ignored
    2. Bot finishes → start listening (STT buffers inbound audio)
    3. Human speaks → STT transcribes → ConversationEngine → bot responds
    4. Barge-in: if human speaks while bot is talking, cancel TTS and listen
    """

    def __init__(
        self,
        conversation_engine: ConversationEngine,
        send_audio_to_twilio: Callable[[bytes], Awaitable[None]],
        send_clear_to_twilio: Callable[[], Awaitable[None]],
        on_action: Callable[[dict], Awaitable[None]],
        stream_sid: str,
    ):
        self._engine = conversation_engine
        self._send_audio = send_audio_to_twilio
        self._send_clear = send_clear_to_twilio
        self._on_action = on_action
        self._stream_sid = stream_sid
        self._tts = create_tts_streamer()
        self._speaking = False  # True while bot is outputting TTS audio
        self._call_sid = stream_sid

        # Audio recording buffers (raw mulaw)
        self._inbound_audio = bytearray()   # what the human said
        self._outbound_audio = bytearray()  # what the bot said

        self._stt = create_stt_provider(on_transcript=self._on_transcript)

    async def start(self):
        """Start STT background task."""
        asyncio.create_task(self._stt.start())

    async def send_opening_greeting(self):
        """Have the bot speak first when the call connects.

        Suppress STT during the greeting so background noise doesn't
        trigger a barge-in before the bot has even spoken.
        """
        self._speaking = True  # Block STT from receiving audio
        try:
            bot_response = await self._engine.inject_system_event(
                "The call just connected. Introduce yourself and state your purpose. Be brief."
            )
            if bot_response and bot_response.say:
                await self._tts.stream(bot_response.say, self._on_tts_chunk)
        finally:
            self._speaking = False
            if hasattr(self._stt, '_audio_buffer'):
                self._stt._audio_buffer.clear()
            logger.info("GREETING DONE — now listening")

    def receive_audio(self, mulaw_bytes: bytes):
        """Called for every inbound audio chunk from Twilio.

        Only feed audio to STT when the bot is NOT speaking.
        This prevents echo and ensures clean turn-taking.
        """
        self._inbound_audio.extend(mulaw_bytes)
        if not self._speaking:
            self._stt.send_audio(mulaw_bytes)

    async def _on_transcript(self, transcript: str, is_final: bool):
        """Called when STT produces a transcript."""
        if not is_final:
            return

        # Filter out garbage transcripts (single short words from background noise)
        words = transcript.split()
        if len(words) <= 1 and len(transcript) < 5:
            logger.info("IGNORED (too short): %r", transcript)
            return

        logger.info("HEARD: %s", transcript)

        # Barge-in: if bot is still speaking, cancel and process what we heard
        if self._speaking:
            logger.info("BARGE-IN: cancelling TTS")
            self._tts.cancel()
            await self._send_clear()
            self._speaking = False

        # Process the human's utterance through the conversation engine
        bot_response = await self._engine.process_utterance(transcript)
        logger.info("BOT SAYS: %s", bot_response.say)
        logger.info("BOT ACTIONS: %s", bot_response.actions)

        action_types = [a.get("type") for a in bot_response.actions]

        # If task_complete but no hang_up, add hang_up
        if "task_complete" in action_types and "hang_up" not in action_types:
            bot_response.actions.append({"type": "hang_up"})
            action_types.append("hang_up")
            logger.info("AUTO-ADDED hang_up (task_complete without hang_up)")

        # NEVER leave dead air. If the bot has nothing to say, force something.
        if not bot_response.say:
            if "task_complete" in action_types or "hang_up" in action_types:
                bot_response.say = "Thank you so much for your help. Goodbye!"
                logger.info("FORCED GOODBYE (bot tried to silently complete)")
            else:
                # Re-ask the LLM with explicit instruction to speak
                logger.info("BOT WAS SILENT — forcing a verbal response")
                followup = await self._engine.inject_system_event(
                    "You just heard what the other person said but you stayed silent. "
                    "You MUST say something back. If you have enough information to complete "
                    "your task, say thank you and goodbye. Otherwise, acknowledge what they "
                    "said and ask for any missing details."
                )
                if followup and followup.say:
                    bot_response = followup
                    action_types = [a.get("type") for a in bot_response.actions]
                else:
                    bot_response.say = "Got it, thank you."

        # Speak the response
        if bot_response.say:
            await self._speak(bot_response.say)

        # If hanging up, wait for Twilio to finish playing the audio.
        # TTS chunks are sent to the WebSocket but Twilio buffers playback.
        if "hang_up" in action_types and bot_response.say:
            play_time = len(bot_response.say) * 0.07  # rough estimate: ~70ms per char
            logger.info("Waiting %.1fs for Twilio to finish playing before hang up", play_time)
            await asyncio.sleep(play_time)

        # Dispatch actions after speaking (and after playback finishes)
        for action in bot_response.actions:
            await self._on_action(action)

    async def _speak(self, text: str):
        """Bot's turn: generate TTS and send to Twilio."""
        self._speaking = True
        # Clear any buffered audio from before we started speaking
        if hasattr(self._stt, '_audio_buffer'):
            self._stt._audio_buffer.clear()
        try:
            await self._tts.stream(text, self._on_tts_chunk)
        finally:
            self._speaking = False
            # Clear buffer again — discard any echo captured during speech
            if hasattr(self._stt, '_audio_buffer'):
                self._stt._audio_buffer.clear()
            logger.info("BOT DONE SPEAKING — now listening")

    async def _on_tts_chunk(self, mulaw_bytes: bytes):
        """Send a chunk of TTS audio to Twilio."""
        self._outbound_audio.extend(mulaw_bytes)
        encoded = base64.b64encode(mulaw_bytes).decode("utf-8")
        await self._send_audio(encoded)

    async def stop(self):
        self._tts.cancel()
        await self._stt.stop()
        self._save_audio()

    def _save_audio(self):
        """Save inbound and outbound audio as WAV files."""
        audio_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "transcripts")
        os.makedirs(audio_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        sid_short = self._call_sid[:12]

        for label, mulaw_data in [("inbound", self._inbound_audio), ("outbound", self._outbound_audio)]:
            if not mulaw_data:
                continue
            pcm = mulaw_to_pcm16(bytes(mulaw_data))
            filepath = os.path.join(audio_dir, f"{ts}_{sid_short}_{label}.wav")
            with wave.open(filepath, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(pcm)
            duration = len(mulaw_data) / 8000
            logger.info("Saved %s audio: %s (%.1fs)", label, filepath, duration)
