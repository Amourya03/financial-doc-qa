import re

def format_response(text: str) -> str:
    if not text:
        return "(no answer)"
    out = text.strip()
    out = re.sub(r"\s+", " ", out)
    return out
