import json
import logging
import subprocess

from config.settings import settings
from llm.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class ClaudeCodeLLM(BaseLLMProvider):
    """Claude Code CLI provider using 'claude -p'."""

    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 512,
    ) -> str:
        # Build the prompt: system context + conversation history
        prompt_parts = [f"SYSTEM INSTRUCTIONS:\n{system}\n"]

        for msg in messages:
            role = "Human" if msg["role"] == "user" else "Assistant"
            prompt_parts.append(f"{role}: {msg['content']}")

        # The last message should be from the user; we want the assistant response
        full_prompt = "\n\n".join(prompt_parts)
        full_prompt += "\n\nRespond with ONLY the JSON object as specified in the system instructions. No other text."

        try:
            cmd = ["claude", "-p", full_prompt, "--max-turns", "1"]
            if settings.llm_model:
                cmd.extend(["--model", settings.llm_model])
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                logger.error("claude -p failed (exit %d): %s", result.returncode, result.stderr)
                raise RuntimeError(f"claude -p failed: {result.stderr}")

            return result.stdout.strip()

        except subprocess.TimeoutExpired:
            logger.error("claude -p timed out")
            raise RuntimeError("claude -p timed out after 30s")
        except FileNotFoundError:
            raise RuntimeError(
                "claude CLI not found. Install Claude Code or use llm_provider=anthropic"
            )
