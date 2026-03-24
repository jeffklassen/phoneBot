import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

from core.json_utils import extract_json
from llm import create_llm_provider

logger = logging.getLogger(__name__)

_llm = create_llm_provider()

PARSER_PROMPT = """Extract structured task information from the user's phone call request.
Return ONLY a JSON object with these fields:
{
  "goal": "<what the bot must accomplish>",
  "target_org": "<organization/person name to call, or null>",
  "phone_number": "<phone number if provided, E.164 preferred, or null>",
  "constraints": "<any timing, preference, or other constraints, or null>",
  "success_criteria": "<how to know the task is done>"
}"""


@dataclass
class ParsedTask:
    goal: str
    target_org: Optional[str]
    phone_number: Optional[str]
    constraints: Optional[str]
    success_criteria: str
    raw_task: str


def _extract_phone_number(text: str) -> Optional[str]:
    """Extract phone number directly from user input via regex."""
    # Match E.164 format (+1XXXXXXXXXX) or common US formats
    match = re.search(r"\+?1?[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}", text)
    if match:
        # Normalize to E.164
        digits = re.sub(r"[^\d]", "", match.group())
        if len(digits) == 10:
            digits = "1" + digits
        if len(digits) == 11 and digits.startswith("1"):
            return f"+{digits}"
    return None


def parse_task(task: str) -> ParsedTask:
    # Extract phone number directly — don't trust the LLM for this
    phone_from_input = _extract_phone_number(task)

    raw = _llm.complete(
        system=PARSER_PROMPT,
        messages=[{"role": "user", "content": task}],
        max_tokens=256,
    )
    raw = extract_json(raw)
    data = json.loads(raw)
    return ParsedTask(
        goal=data.get("goal", task),
        target_org=data.get("target_org"),
        phone_number=phone_from_input or data.get("phone_number"),
        constraints=data.get("constraints"),
        success_criteria=data.get("success_criteria", "Task completed successfully"),
        raw_task=task,
    )
