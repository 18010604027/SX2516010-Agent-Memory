from __future__ import annotations

import json
import re
from typing import Any

from textworld_llm.prompting import compact


MEMORY_ACTIVATOR_SYSTEM_PROMPT = """You convert retrieved external memory into internal working memory for a TextWorld agent.

Use memory only when it fits the current objective, observation, inventory, and admissible commands.
Do not output a copied historical action sequence. If recommending an action, it must be copied exactly
from the current admissible command list.
Do not transfer map topology across episodes. Historical directions such as "go north" or "go west"
are unreliable in a new game unless the current observation itself leaves only one navigation choice.

Return only valid JSON with this schema:
{
  "goal_focus": "...",
  "relevant_context": ["..."],
  "constraints": ["..."],
  "recommended_action": "...",
  "avoid": ["..."]
}
"""


def build_activation_prompt(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    memories: list[dict[str, Any]],
) -> str:
    payload = {
        "current_state": {
            "objective": compact(objective, 800),
            "observation": compact(observation, 1200),
            "inventory": compact(inventory, 500),
            "admissible_commands": admissible[:90],
        },
        "retrieved_external_memory": [compact_memory_item(item) for item in memories[:6]],
    }
    return (
        "Project the retrieved external memory into concise internal working memory for the next decision.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_activation_json(text: str, admissible: list[str] | None = None) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end >= start:
        raw = raw[start : end + 1]
    return normalize_activation(json.loads(raw), admissible or [])


def normalize_activation(value: dict[str, Any], admissible: list[str]) -> dict[str, Any]:
    allowed = {cmd.lower(): cmd for cmd in admissible}
    action = str(value.get("recommended_action", "")).strip()
    action = allowed.get(action.lower(), "") if action else ""
    if is_navigation_action(action) and count_navigation_actions(admissible) > 1:
        action = ""
    return {
        "kind": "working",
        "goal_focus": str(value.get("goal_focus", "")).strip(),
        "relevant_context": list_of_strings(value.get("relevant_context", []), limit=6),
        "constraints": list_of_strings(value.get("constraints", []), limit=6),
        "recommended_action": action,
        "avoid": list_of_strings(value.get("avoid", []), limit=8),
    }


def heuristic_activation(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    memories: list[dict[str, Any]],
) -> dict[str, Any]:
    lessons = []
    constraints = []
    avoid = []
    recommended = ""
    lower_commands = {cmd.lower(): cmd for cmd in admissible}
    for item in memories:
        if item.get("kind") == "insight" and item.get("lesson"):
            lessons.append(item["lesson"])
            avoid.extend(item.get("avoid", []))
        elif item.get("kind") == "task":
            if item.get("reusable_strategy"):
                lessons.append(item["reusable_strategy"])
            constraints.extend(item.get("failure_modes", []))
            avoid.extend(item.get("failed_actions", []))
        elif item.get("kind") == "failure":
            if item.get("repair_strategy"):
                lessons.append(f"Error reflection: {item['repair_strategy']}")
            if item.get("likely_cause"):
                constraints.append(item["likely_cause"])
            constraints.extend(item.get("failure_modes", []))
            avoid.extend(item.get("avoid", []))
            avoid.extend(item.get("failed_actions", []))
        elif item.get("kind") == "interaction" and item.get("outcome"):
            action = str(item.get("action", "")).strip()
            if action in admissible and (not is_navigation_action(action) or count_navigation_actions(admissible) <= 1):
                lessons.append(f"In a similar current state, action {action!r} led to: {item['outcome']}")
                if not recommended:
                    recommended = action

    candidates: list[str] = []
    if "inventory" in lower_commands and not inventory.strip():
        candidates.append(lower_commands["inventory"])
    if count_navigation_actions(admissible) == 1:
        candidates.append(next(cmd for cmd in admissible if is_navigation_action(cmd)))
    if not recommended:
        recommended = next((candidate for candidate in candidates if candidate), "")

    return {
        "kind": "working",
        "goal_focus": compact(objective, 260),
        "relevant_context": [compact(x, 260) for x in lessons[:6]],
        "constraints": [compact(x, 200) for x in constraints[:6]],
        "recommended_action": recommended,
        "avoid": sorted({compact(x, 120) for x in avoid if x})[:8],
    }


def compact_memory_item(item: dict[str, Any]) -> dict[str, Any]:
    kind = item.get("kind", "")
    if kind == "interaction":
        return {
            "kind": "interaction",
            "action": compact(item.get("action", ""), 120),
            "observation": compact(item.get("observation", ""), 350),
            "inventory": compact(item.get("inventory", ""), 180),
            "outcome": compact(item.get("outcome", ""), 350),
        }
    if kind == "task":
        return {
            "kind": "task",
            "objective": compact(item.get("objective", ""), 300),
            "reflection": compact(item.get("reflection", ""), 350),
            "reusable_strategy": compact(item.get("reusable_strategy", ""), 350),
            "failure_modes": item.get("failure_modes", [])[:6],
        }
    if kind == "failure":
        return {
            "kind": "failure",
            "objective": compact(item.get("objective", ""), 300),
            "failure_point": compact(item.get("failure_point", ""), 300),
            "likely_cause": compact(item.get("likely_cause", ""), 300),
            "repair_strategy": compact(item.get("repair_strategy", ""), 400),
            "avoid": item.get("avoid", [])[:8],
            "failed_actions": item.get("failed_actions", [])[:8],
        }
    if kind == "insight":
        return {
            "kind": "insight",
            "pattern": compact(item.get("pattern", ""), 200),
            "lesson": compact(item.get("lesson", ""), 350),
            "avoid": item.get("avoid", [])[:8],
        }
    return {"kind": kind, "summary": compact(json.dumps(item, ensure_ascii=False), 500)}


def list_of_strings(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x).strip() for x in value if str(x).strip()][:limit]


def is_navigation_action(action: str) -> bool:
    return action.lower().startswith("go ")


def count_navigation_actions(admissible: list[str]) -> int:
    return sum(1 for cmd in admissible if is_navigation_action(cmd))


def mentions_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def first_matching_action(admissible: list[str], patterns: list[str]) -> str:
    for pattern in patterns:
        regex = re.compile(pattern, re.IGNORECASE)
        for command in admissible:
            if regex.search(command):
                return command
    return ""
