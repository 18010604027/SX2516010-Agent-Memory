from __future__ import annotations

import json
import re
from typing import Any

from textworld_llm.prompting import compact


PLANNER_SYSTEM_PROMPT = """You are the Planner Agent in a multi-agent TextWorld system.

Your job is to propose the next high-level intent and one concrete candidate action.
The concrete action must be copied exactly from the current admissible command list when possible.
Use the current text state and memory as constraints, not as an action history to replay.

Return only valid JSON:
{
  "intent": "...",
  "candidate_action": "...",
  "rationale": "...",
  "risks": ["..."]
}
"""


CRITIC_SYSTEM_PROMPT = """You are the Critic Agent in a multi-agent TextWorld system.

Check whether the Actor Agent's proposed action is safe and worthwhile for the current state, and
enforce the memory brief. Reject (set approved=false and replace) an action when it:
- is not in the current admissible command list,
- repeats a recently failed action,
- matches an "avoid" item or a known waste/loop pattern in the critic brief,
- violates a precondition the brief says must hold first,
- re-runs known state with no new progress (re-reading already-known info, re-entering a room with
  nothing new, opening something then not exploring the new access, or any no-progress loop) while an
  untried frontier from the brief or admissible list is still available.
When you replace an action, copy the replacement exactly from the admissible command list, preferring
an untried frontier that opens access or reaches a new area. Keep this judgment general: never assume
the game's domain or hard-code domain-specific rules; rely only on the current state and the brief.

Return only valid JSON:
{
  "approved": true,
  "final_action": "...",
  "reason": "..."
}
"""


def build_planner_prompt(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    working_memory: dict[str, Any] | None,
    role_brief: dict[str, Any] | None,
    structured_task_guidance: dict[str, Any] | None,
    transcript: list[dict[str, str]],
) -> str:
    payload = {
        "objective": compact(objective, 800),
        "observation": compact(observation, 1200),
        "inventory": compact(inventory, 500),
        "admissible_commands": admissible[:90],
        "working_memory": working_memory or {},
        "planner_brief": role_brief or {},
        "structured_task_guidance": structured_task_guidance or {},
        "recent_transcript": transcript[-6:],
    }
    return "Plan the next action for this TextWorld state using the episode-level workflow brief.\n\n" + json.dumps(payload, ensure_ascii=False)


def build_critic_prompt(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    working_memory: dict[str, Any] | None,
    role_brief: dict[str, Any] | None,
    structured_task_guidance: dict[str, Any] | None,
    transcript: list[dict[str, str]],
    planner_output: dict[str, Any] | None,
    actor_action: str,
) -> str:
    payload = {
        "objective": compact(objective, 800),
        "observation": compact(observation, 1200),
        "inventory": compact(inventory, 500),
        "admissible_commands": admissible[:90],
        "working_memory": working_memory or {},
        "critic_brief": role_brief or {},
        "structured_task_guidance": structured_task_guidance or {},
        "recent_transcript": transcript[-6:],
        "planner_output": planner_output or {},
        "actor_action": actor_action,
    }
    return "Review the Actor Agent action before it is sent to the environment.\n\n" + json.dumps(payload, ensure_ascii=False)


def parse_planner_json(text: str, admissible: list[str]) -> dict[str, Any]:
    value = _loads_json_object(text)
    action = _admissible_action(str(value.get("candidate_action", "")).strip(), admissible)
    return {
        "intent": str(value.get("intent", "")).strip(),
        "candidate_action": action,
        "rationale": str(value.get("rationale", "")).strip(),
        "risks": _list_of_strings(value.get("risks", []), 6),
    }


def parse_critic_json(text: str, admissible: list[str], fallback_action: str) -> dict[str, Any]:
    value = _loads_json_object(text)
    final_action = _admissible_action(str(value.get("final_action", "")).strip(), admissible)
    if not final_action:
        final_action = _admissible_action(fallback_action, admissible) or fallback_action
    return {
        "approved": bool(value.get("approved", False)),
        "final_action": final_action,
        "reason": str(value.get("reason", "")).strip(),
    }


def heuristic_planner(
    objective: str,
    admissible: list[str],
    working_memory: dict[str, Any] | None,
    structured_task_guidance: dict[str, Any] | None,
    role_brief: dict[str, Any] | None = None,
) -> dict[str, Any]:
    guidance_action = (structured_task_guidance or {}).get("recommended_action", "")
    memory_action = (working_memory or {}).get("recommended_action", "")
    action = _admissible_action(guidance_action, admissible) or _admissible_action(memory_action, admissible)
    return {
        "intent": compact((structured_task_guidance or {}).get("next_direction", "") or objective, 260),
        "candidate_action": action,
        "rationale": compact(
            "Use the episode workflow brief as high-level guidance; concrete actions must still fit the current state. "
            + "; ".join((role_brief or {}).get("key_points", [])[:3]),
            420,
        ),
        "risks": (role_brief or {}).get("constraints", [])[:4],
    }


def heuristic_critic(
    admissible: list[str],
    transcript: list[dict[str, str]],
    planner_output: dict[str, Any] | None,
    actor_action: str,
    structured_task_guidance: dict[str, Any] | None,
    actor_output: str = "",
    inventory: str = "",
    role_brief: dict[str, Any] | None = None,
    observation: str = "",
) -> dict[str, Any]:
    recent_failed = {item["action"] for item in transcript[-6:] if item.get("valid") == "False"}
    actor = _admissible_action(actor_action, admissible)
    task_action = _admissible_action((structured_task_guidance or {}).get("recommended_action", ""), admissible)
    planner_action = _admissible_action((planner_output or {}).get("candidate_action", ""), admissible)

    final_action = actor
    reason = "Actor action is admissible."
    approved = bool(actor)
    brief_text = " ".join(
        (role_brief or {}).get("constraints", [])
        + (role_brief or {}).get("avoid", [])
        + (role_brief or {}).get("key_points", [])
    ).lower()
    repeated_low_value = final_action in {"inventory", "look"} and any(
        item.get("action") == final_action for item in transcript[-3:]
    )
    waste_brief = any(token in brief_text for token in ["waste", "loop", "low-progress", "ping-pong"])
    repeated_with_waste_warning = bool(final_action) and waste_brief and any(
        item.get("action", "").lower() == final_action.lower() for item in transcript[-4:]
    )
    # Generic no-progress loop veto: if the proposed action is an inspect/move action
    # already executed 3+ times this episode, veto it regardless of whether an untried
    # frontier exists — at this point any alternative is better than repeating the same
    # movement. The replacement chain below prefers untried frontiers first, then falls
    # back to first_useful_action which picks the first non-movement admissible command.
    total_repeat = sum(
        1 for item in transcript if item.get("action", "").strip().lower() == (final_action or "").strip().lower()
    )
    untried_frontier = first_untried_frontier(admissible, transcript, final_action)
    # Also detect a cyclic movement pattern: ≥4 of the last 6 actions are all "go *"
    recent_six = [item.get("action", "").strip().lower() for item in transcript[-6:] if item.get("action", "").strip()]
    movement_cycle = sum(1 for a in recent_six if a.startswith("go ")) >= 4
    loop_veto = (
        bool(final_action)
        and (total_repeat >= 3 or movement_cycle)
        and (
            final_action in {"inventory", "look"}
            or final_action.lower().startswith(("examine ", "go ", "open ", "close "))
        )
    )

    tried_this_episode = {item.get("action", "").strip().lower() for item in transcript}
    if not final_action or final_action in recent_failed or repeated_low_value or repeated_with_waste_warning or loop_veto:
        # When a movement cycle is detected, skip recovery_search_action (which only returns
        # another go-direction) and go straight to first_useful_action to pick a non-movement action.
        useful_candidates = [cmd for cmd in admissible if cmd != final_action]
        if movement_cycle:
            final_action = (
                untried_frontier
                or task_action
                or first_useful_action(useful_candidates, tried=tried_this_episode)
            )
        else:
            final_action = (
                untried_frontier
                or task_action
                or recovery_search_action(admissible, transcript, final_action, inventory)
                or non_stale_action(planner_action, final_action)
                or first_useful_action(useful_candidates, tried=tried_this_episode)
            )
        approved = False
        reason = "Actor action was missing, stale, wasteful, repeated, or stuck in a no-progress loop; replaced with an untried frontier or current admissible alternative."
    elif task_action and final_action != task_action:
        final_action = task_action
        approved = False
        reason = "Structured task guidance has a more specific current action."
    elif "inventory loop" in brief_text and final_action == "inventory":
        final_action = task_action or non_stale_action(planner_action, final_action) or first_useful_action(
            [cmd for cmd in admissible if cmd != final_action]
        )
        approved = False
        reason = "Critic brief warns against inventory loops; replaced with a progress-oriented action."
    memory_replacement = memory_avoid_replacement(final_action, admissible, role_brief, task_action, planner_action)
    if memory_replacement:
        final_action = memory_replacement
        approved = False
        reason = "Memory marks the proposed action as a known failure; replaced with a current admissible alternative."
    return {"approved": approved, "final_action": final_action or actor_action, "reason": reason}


def project_memory_to_roles(objective: str, memories: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Project task-level memories into role-specific briefs.

    This is a lightweight, deterministic analogue of G-Memory's role projector.
    It does not replay trajectories. It turns retrieved task summaries, failure
    reflections, and insights into stable workflow guidance for each role.
    """
    base_workflow = [
        "Use the current objective, observation, inventory, and admissible commands as the source of truth.",
        "Use memory as task-level workflow guidance, not as a source of copied actions.",
        "Do not assume the task domain; infer prerequisites and final steps only from current text or retrieved memory.",
    ]
    lessons: list[str] = []
    constraints: list[str] = []
    avoid: list[str] = []
    waste: list[str] = []
    preconditions: list[str] = []
    frontiers: list[str] = []
    for item in memories:
        kind = item.get("kind", "")
        if kind in {"task", "episode"}:
            if item.get("reusable_strategy"):
                lessons.append(item["reusable_strategy"])
            if item.get("reflection"):
                lessons.append(item["reflection"])
            constraints.extend(item.get("failure_modes", []))
            avoid.extend(item.get("failed_actions", []))
            waste.extend(item.get("waste_steps", []))
            waste.extend(item.get("wasteful_repeats", []))
        elif kind == "failure":
            if item.get("next_recovery_focus"):
                lessons.append("Recovery focus: " + item["next_recovery_focus"])
            if item.get("repair_strategy"):
                lessons.append(item["repair_strategy"])
            if item.get("likely_cause"):
                constraints.append(item["likely_cause"])
            constraints.extend(item.get("failure_modes", []))
            preconditions.extend(item.get("missing_prerequisites", []))
            frontiers.extend(item.get("unexplored_frontiers", []))
            waste.extend(item.get("waste_steps", []))
            waste.extend(item.get("wasteful_repeats", []))
            avoid.extend(item.get("avoid", []))
            avoid.extend(item.get("failed_actions", []))
        elif kind == "insight":
            suggestion = item.get("suggestion") or item.get("lesson")
            if suggestion:
                lessons.append(suggestion)
            if item.get("failure_risk"):
                # Frame as a warning, not a hard constraint
                lessons.append("Warning: " + item["failure_risk"])
            preconditions.extend(item.get("preconditions", []))
            waste.extend(item.get("waste_patterns", []))
            # insight avoid items are too specific; skip them to avoid over-constraining

    frontiers = dedupe_text(frontiers, 6)
    frontier_hint = (
        ["When progress stalls, prefer untried frontiers from memory before re-inspecting known state: " + "; ".join(frontiers[:4])]
        if frontiers
        else []
    )
    lessons = dedupe_text(base_workflow + frontier_hint + lessons, 8)
    preconditions = dedupe_text(preconditions, 8)
    waste = dedupe_text(waste, 8)
    constraints = dedupe_text(preconditions + constraints, 10)
    avoid = dedupe_text(waste + avoid, 12)
    return {
        "planner": {
            "kind": "role_brief",
            "role": "planner",
            "goal_focus": compact(objective, 260),
            "key_points": lessons[:6],
            "constraints": constraints[:6],
            "avoid": avoid[:4],
        },
        "actor": {
            "kind": "role_brief",
            "role": "actor",
            "goal_focus": "Execute the current step while respecting the episode workflow.",
            "key_points": lessons[:4],
            "constraints": [
                "Copy the final action from current admissible commands whenever possible.",
                "Do not replay historical actions from memory.",
            ]
            + preconditions[:3],
            "avoid": avoid[:6],
        },
        "critic": {
            "kind": "role_brief",
            "role": "critic",
            "goal_focus": "Reject actions that violate current state constraints, workflow stage, or known failure modes.",
            "key_points": lessons[:4],
            "constraints": constraints[:6],
            "avoid": avoid[:8],
        },
    }


def summarize_recent_progress(
    transcript: list[dict[str, str]],
    inventory: str,
    admissible: list[str],
) -> dict[str, Any]:
    """Deterministic per-step progress signal from the live trajectory.

    Unlike the retrieved memory brief (which is static for the whole episode),
    this reflects the current stage: how far the run is, what is held now, which
    actions were just repeated, and which admissible frontiers remain untried.
    It is fully task-agnostic and computed only from the episode so far.
    """
    taken_all = {item.get("action", "").strip().lower() for item in transcript if item.get("action", "").strip()}
    recent_actions = [item.get("action", "").strip().lower() for item in transcript[-6:] if item.get("action", "").strip()]
    counts: dict[str, int] = {}
    for action in recent_actions:
        counts[action] = counts.get(action, 0) + 1
    repeated = sorted(action for action, count in counts.items() if count >= 2)
    untried_frontiers = [
        cmd
        for cmd in admissible
        if cmd.lower() not in taken_all
        and cmd.lower() not in {"look", "inventory"}
        and cmd.lower().startswith(("go ", "open ", "unlock ", "enter "))
    ]
    constraints: list[str] = [f"Steps used so far: {len(transcript)}."]
    if untried_frontiers:
        constraints.append("Untried frontiers available now: " + "; ".join(untried_frontiers[:5]))
    avoid: list[str] = []
    if repeated:
        avoid.append("Recently repeated without new progress, do not repeat unless state changed: " + "; ".join(repeated[:5]))
    return {
        "kind": "working",
        "goal_focus": "Current episode progress (live, not historical memory).",
        "relevant_context": [f"Inventory now: {compact(inventory, 200)}"],
        "constraints": constraints,
        "recommended_action": "",
        "avoid": avoid,
    }


def render_multiagent_context(planner: dict[str, Any] | None, critic: dict[str, Any] | None = None) -> dict[str, Any]:
    context = {
        "kind": "working",
        "goal_focus": "Multi-agent coordination for the next action.",
        "relevant_context": [],
        "constraints": [],
        "recommended_action": "",
        "avoid": [],
    }
    if planner:
        context["goal_focus"] = planner.get("intent", "") or context["goal_focus"]
        context["relevant_context"].append(f"Planner rationale: {planner.get('rationale', '')}")
        if planner.get("candidate_action"):
            context["constraints"].append(f"Planner candidate, only if still appropriate: {planner.get('candidate_action', '')}")
        context["constraints"].extend(planner.get("risks", []))
    if critic:
        context["constraints"].append(f"Critic check: {critic.get('reason', '')}")
        context["recommended_action"] = critic.get("final_action", "") or context["recommended_action"]
    return context


def memory_avoid_replacement(
    action: str,
    admissible: list[str],
    role_brief: dict[str, Any] | None,
    guidance_action: str = "",
    planner_action: str = "",
) -> str:
    """Return a safer action when retrieved memory explicitly forbids one.

    This is the execution-side counterpart of failure memory: an exact avoided
    action should not be sent again just because the parser currently accepts it.
    """
    if not action:
        return ""
    avoid_actions = exact_avoid_actions(role_brief, admissible)
    if action.strip().lower() not in avoid_actions:
        return ""

    for candidate in [guidance_action, planner_action]:
        candidate = _admissible_action(candidate, admissible)
        if candidate and candidate.strip().lower() not in avoid_actions:
            return candidate

    for preferred in ["look", "inventory"]:
        candidate = _admissible_action(preferred, admissible)
        if candidate and candidate.strip().lower() not in avoid_actions:
            return candidate
    return first_useful_action([cmd for cmd in admissible if cmd.strip().lower() not in avoid_actions])


def exact_avoid_actions(role_brief: dict[str, Any] | None, admissible: list[str]) -> set[str]:
    admissible_lowers = {cmd.strip().lower() for cmd in admissible}
    actions: set[str] = set()
    for item in (role_brief or {}).get("avoid", []):
        text = str(item).strip()
        lower = text.lower()
        if lower in admissible_lowers or lower in {"inventory", "look"}:
            actions.add(lower)
    return actions


def first_useful_action(admissible: list[str], tried: set[str] | None = None) -> str:
    tried_lower = tried or set()
    # Prefer untried non-movement actions first (highest value: novel task-completing actions)
    for cmd in admissible:
        lower = cmd.lower()
        if lower in tried_lower:
            continue
        if lower not in {"inventory", "look"} and not lower.startswith(("go ", "examine ", "close ", "drop ", "put ")):
            return cmd
    # Then any untried non-movement admissible
    for cmd in admissible:
        lower = cmd.lower()
        if lower in tried_lower:
            continue
        if lower not in {"inventory", "look"} and not lower.startswith(("go ", "examine ")):
            return cmd
    # Fall back to any non-look/inventory
    for cmd in admissible:
        lower = cmd.lower()
        if lower not in {"inventory", "look"} and not lower.startswith(("go ", "examine ")):
            return cmd
    for cmd in admissible:
        if cmd.lower() == "look":
            return cmd
    for cmd in admissible:
        if cmd.lower() == "inventory":
            return cmd
    return admissible[0] if admissible else "look"


def non_stale_action(candidate: str, stale_action: str) -> str:
    return candidate if candidate and candidate != stale_action else ""


def first_untried_frontier(admissible: list[str], transcript: list[dict[str, str]], exclude: str) -> str:
    """Return an admissible access/move command never executed this episode.

    Prefers commands that open access or reach new areas (open/unlock/enter/go),
    which is the generic way out of a no-progress loop. Stays task-agnostic: the
    candidates come straight from the current admissible command list.
    """
    taken = {item.get("action", "").strip().lower() for item in transcript}
    exclude_lower = (exclude or "").strip().lower()
    for prefix in ("open ", "unlock ", "enter ", "go "):
        for cmd in admissible:
            lower = cmd.lower()
            if lower == exclude_lower or lower in taken:
                continue
            if lower.startswith(prefix):
                return cmd
    return ""


def recovery_search_action(
    admissible: list[str],
    transcript: list[dict[str, str]],
    stale_action: str,
    inventory: str,
) -> str:
    recent_actions = [item.get("action", "").lower() for item in transcript[-8:]]
    allowed = {cmd.lower(): cmd for cmd in admissible if cmd != stale_action}
    for lower, original in allowed.items():
        if lower.startswith("open ") and lower not in recent_actions:
            return original
    for lower, original in allowed.items():
        if lower.startswith("go ") and lower not in recent_actions[-2:]:
            return original
    return ""


def dedupe_text(items: list[str], limit: int) -> list[str]:
    seen = set()
    result = []
    for item in items:
        text = compact(str(item), 260)
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= limit:
            break
    return result


def _loads_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end >= start:
        raw = raw[start : end + 1]
    value = json.loads(raw)
    return value if isinstance(value, dict) else {}


def _admissible_action(action: str, admissible: list[str]) -> str:
    allowed = {cmd.lower(): cmd for cmd in admissible}
    return allowed.get(action.strip().lower(), "") if action else ""


def _list_of_strings(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()][:limit]
