from __future__ import annotations

import re
from typing import Any


ACTION_RE = re.compile(r"^Action\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


SYSTEM_PROMPT = """You are a ReAct agent playing an unknown TextWorld text game.

Your goal is to complete the current objective through repeated interaction with
the environment. At each step, read the objective and current observation,
track what has already happened, use inventory when relevant, explore when
needed, satisfy prerequisites before dependent actions, and recover from
mistakes by choosing a different currently admissible command.

Reply in exactly this format:
Thought: <one short sentence>
Action: <one command to send to the game>

Rules:
- Output exactly one Action.
- The Action must be copied exactly from the admissible command list whenever that list is non-empty.
- Use only the current objective, observation, inventory, admissible commands, recent feedback, and retrieved memory.
- Do not assume the game type, domain, objects, tools, or final action in advance.
- Infer task-specific rules only from text that appears in this episode or in retrieved memory.
- If an action failed before, choose a different concrete action.
- Never copy an action from memory unless it is currently listed as admissible.
"""


def compact(text: str, limit: int = 1800) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:limit]


def parse_action(output: str) -> str:
    matches = ACTION_RE.findall(output)
    if matches:
        return matches[-1].strip().strip("`")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1].strip("`") if lines else "look"


def normalize_action(action: str, admissible: list[str]) -> str:
    raw = action.strip().strip("`")
    lower_map = {cmd.lower(): cmd for cmd in admissible}
    return lower_map.get(raw.lower(), raw)


def render_memory(memories: list[dict[str, Any]]) -> str:
    blocks = []
    for item in memories:
        if item["kind"] == "insight":
            suggestion = item.get("suggestion") or item.get("lesson", "")
            blocks.append(
                "Insight memory (critical experience, not a next-action command):\n"
                f"- Suggestion: {suggestion}\n"
                f"- Failure risk: {item.get('failure_risk', '')}\n"
                f"- Preconditions: {'; '.join(item.get('preconditions', [])[:6])}\n"
                f"- Waste patterns: {'; '.join(item.get('waste_patterns', [])[:6])}\n"
                f"- Scope: {item.get('scope', '')}\n"
                f"- Avoid: {', '.join(item.get('avoid', [])[:8])}"
            )
        elif item["kind"] == "interaction":
            blocks.append(
                "Interaction memory:\n"
                f"- Similar observation: {compact(item.get('observation', ''), 260)}\n"
                f"- Inventory snapshot: {compact(item.get('inventory', ''), 180)}\n"
                f"- Prior outcome: {compact(item.get('outcome', ''), 260)}\n"
                "- Use only as context; pick action only from current admissible commands."
            )
        elif item["kind"] == "working":
            blocks.append(
                "Internal working memory:\n"
                f"- Goal focus: {compact(item.get('goal_focus', ''), 260)}\n"
                f"- Relevant context: {'; '.join(item.get('relevant_context', [])[:6])}\n"
                f"- Constraints: {'; '.join(item.get('constraints', [])[:6])}\n"
                f"- Recommended admissible action: {item.get('recommended_action', '')}\n"
                f"- Avoid: {', '.join(item.get('avoid', [])[:8])}\n"
                "- This is a compressed projection of external memory, not an action history."
            )
        elif item["kind"] == "role_brief":
            blocks.append(
                f"{item.get('role', 'agent').title()} memory brief:\n"
                f"- Goal focus: {compact(item.get('goal_focus', ''), 260)}\n"
                f"- Key points: {'; '.join(item.get('key_points', [])[:6])}\n"
                f"- Constraints: {'; '.join(item.get('constraints', [])[:6])}\n"
                f"- Avoid: {', '.join(item.get('avoid', [])[:8])}\n"
                "- Treat this as task-level guidance, not as a next-action command."
            )
        elif item["kind"] == "task":
            blocks.append(
                "Task memory summary:\n"
                f"- Similar objective: {compact(item.get('objective', ''), 300)}\n"
                f"- Outcome: success={item.get('success')} score={item.get('final_score')}\n"
                f"- Completed phases last time: {'; '.join(item.get('completed_phases', [])[:6])}\n"
                f"- Failed actions to avoid if still relevant: {', '.join(item.get('failed_actions', [])[:8])}\n"
                f"- Reflection: {compact(item.get('reflection', ''), 400)}\n"
                f"- Reusable strategy: {compact(item.get('reusable_strategy', ''), 400)}\n"
                f"- Failure modes: {', '.join(item.get('failure_modes', [])[:5])}\n"
                "- Do not copy historical actions unless they are currently admissible."
            )
        elif item["kind"] == "failure":
            blocks.append(
                "Error reflection memory:\n"
                f"- Similar objective: {compact(item.get('objective', ''), 300)}\n"
                f"- Completed phases last time: {'; '.join(item.get('completed_phases', [])[:6])}\n"
                f"- Got stuck at: {compact(item.get('current_failure_stage', '') or item.get('failure_point', ''), 300)}\n"
                f"- Likely cause: {compact(item.get('likely_cause', ''), 300)}\n"
                f"- Missing prerequisites: {'; '.join(item.get('missing_prerequisites', [])[:6])}\n"
                f"- Unexplored frontiers to try first: {'; '.join(item.get('unexplored_frontiers', [])[:6])}\n"
                f"- Next recovery focus: {compact(item.get('next_recovery_focus', '') or item.get('repair_strategy', ''), 400)}\n"
                f"- Wasteful repeats to avoid: {'; '.join((item.get('wasteful_repeats', []) or item.get('waste_steps', []))[:6])}\n"
                f"- Avoid if still relevant: {', '.join((item.get('avoid', []) + item.get('failed_actions', []))[:8])}\n"
                "- Use this to recover from similar errors; explore frontiers before replaying known state; do not replay failed actions."
            )
        else:
            blocks.append(
                "Episode memory:\n"
                f"- Objective: {compact(item.get('objective', ''), 300)}\n"
                f"- Success: {item.get('success')}\n"
                f"- Useful recent actions: {', '.join(item.get('useful_actions', [])[-8:])}\n"
                f"- Failed actions: {', '.join(item.get('failed_actions', [])[:8])}\n"
                f"- Reflection: {compact(item.get('reflection', ''), 400)}"
            )
    return "\n\n".join(blocks)


def render_prompt(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    transcript: list[dict[str, str]],
    memories: list[dict[str, Any]],
    structured_task_guidance: dict[str, Any] | None = None,
) -> str:
    recent = "\n".join(
        f"Step {x['step']}: action={x['action']!r}; valid={x['valid']}; feedback={compact(x['feedback'], 500)}"
        for x in transcript[-6:]
    )
    parts = [
        f"Objective: {compact(objective, 800)}",
        f"Observation: {compact(observation)}",
        f"Inventory: {compact(inventory, 700)}",
        "Admissible commands:\n" + "\n".join(f"- {cmd}" for cmd in admissible[:90]),
    ]
    memory_text = render_memory(memories)
    if memory_text:
        parts.append(f"Long-term memory:\n{memory_text}")
    if structured_task_guidance:
        parts.append("Structured task guidance:\n" + "\n".join(f"- {k}: {v}" for k, v in structured_task_guidance.items()))
    if recent:
        parts.append(f"Recent transcript:\n{recent}")
    parts.append("Choose the next action.")
    return "\n\n".join(parts)
