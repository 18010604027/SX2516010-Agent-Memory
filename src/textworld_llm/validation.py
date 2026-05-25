from __future__ import annotations


INVALID_FEEDBACK_MARKERS = (
    "i don't understand",
    "you can't",
    "you cannot",
    "that's not a verb i recognise",
    "that's not a verb i recognize",
    "not something you can",
)


def action_was_accepted(action: str, admissible: list[str], feedback: str) -> bool:
    if action in admissible:
        return True
    lowered = (feedback or "").lower()
    return not any(marker in lowered for marker in INVALID_FEEDBACK_MARKERS)
