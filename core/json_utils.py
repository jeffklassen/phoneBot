import re


def extract_json(text: str) -> str:
    """Extract JSON from LLM response, handling code fences and extra text."""
    text = text.strip()

    # Strip markdown code fences
    if "```" in text:
        # Extract content between first pair of ```
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
        elif len(parts) == 2:
            text = parts[1]
        # Strip optional language tag (json, JSON, etc.)
        text = re.sub(r"^[a-zA-Z]*\n?", "", text, count=1)

    text = text.strip()

    # If there's still extra text around the JSON, find the JSON object
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group()

    return text
