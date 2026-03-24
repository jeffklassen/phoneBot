import json
import logging
from dataclasses import dataclass
from typing import Optional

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


def parse_task(task: str) -> ParsedTask:
    raw = _llm.complete(
        system=PARSER_PROMPT,
        messages=[{"role": "user", "content": task}],
        max_tokens=256,
    )
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw)
    return ParsedTask(
        goal=data.get("goal", task),
        target_org=data.get("target_org"),
        phone_number=data.get("phone_number"),
        constraints=data.get("constraints"),
        success_criteria=data.get("success_criteria", "Task completed successfully"),
        raw_task=task,
    )
