from __future__ import annotations

import json
import re
from typing import Any

from textworld_llm.prompting import compact


MEMORY_CURATOR_SYSTEM_PROMPT = """You curate long-term memory for a TextWorld agent.

Convert one completed episode into reusable memory.
Do not copy a full action sequence. Preserve useful history only as concise task summaries,
state-independent strategies, and critical warnings about invalid, risky, or wasteful behavior.
Do not memorize fixed room topology, directions, or exact object locations as if they were universal.
If a location or object mattered, express it conditionally, e.g. "if the required tool is visible, obtain it before using tool-dependent actions"
instead of "the tool is on the table". Prefer rules about prerequisites, ordering, admissible commands,
and error recovery.

You must also extract a structured "progress_state" by reading the trajectory the way a
key-step extractor would: compress what actually advanced the task into phases, diagnose where the
run stalled, and turn the gap into the most actionable recovery focus for next time. Derive every
field ONLY from the given objective, observations, feedback, inventory, and admissible commands of
this episode. Never assume the game domain, never invent objects, tools, or rooms that the text did
not show. The progress_state fields are:
- completed_phases: ordered subgoals that the trajectory clearly achieved (e.g. score rose, a needed
  object entered inventory, a barrier was opened). State them at coarse granularity, not per command.
- current_failure_stage: the single phase where the run got stuck or ended, in one sentence.
- missing_prerequisites: conditions the objective/feedback imply are still unmet (only what the text supports).
- unexplored_frontiers: concrete next places/actions the agent never tried, taken from admissible
  commands that open access or reach new areas, or from objects mentioned but never used.
- next_recovery_focus: the single highest-value thing a future run in a similar task should do first.
- wasteful_repeats: repeated low-progress behavior that burned budget without changing score or state.

Insights are not next-step commands. Write at most 2 high-level insights. Each insight's "suggestion"
MUST use the causal "X, because Y" form (a general principle, then its reason). Insights must be
mutually consistent (never contradict each other), must NOT mention this episode's specific objects,
rooms, or directions, and must NOT be a replay of a concrete action list. Prefer principles about
prerequisites, ordering, systematic exploration of frontiers, and recovery from no-progress loops.
Also provide 3-8 retrieval keywords for each task/insight. Prefer concrete
subgoals, required objects/tools, failure types, and waste patterns over generic words.
Use failure_window and planner/critic traces to extract why progress stalled.
If advice can only be phrased as a direct command, rewrite it as a conditional
checklist rule (precondition -> action family -> risk).

Return only valid JSON with this schema:
{
  "task": {
    "summary": "...",
    "reusable_strategy": "...",
    "failure_modes": ["..."],
    "retrieval_keywords": ["..."]
  },
  "error_reflection": {
    "failure_point": "...",
    "likely_cause": "...",
    "repair_strategy": "...",
    "avoid": ["..."],
    "waste_steps": ["..."]
  },
  "progress_state": {
    "completed_phases": ["..."],
    "current_failure_stage": "...",
    "missing_prerequisites": ["..."],
    "unexplored_frontiers": ["..."],
    "next_recovery_focus": "...",
    "wasteful_repeats": ["..."]
  },
  "insights": [
    {
      "pattern": "...",
      "suggestion": "X, because Y",
      "failure_risk": "...",
      "preconditions": ["..."],
      "waste_patterns": ["..."],
      "scope": "...",
      "retrieval_keywords": ["..."],
      "avoid": ["..."]
    }
  ]
}
"""


def build_curation_prompt(result: dict[str, Any]) -> str:
    full_steps = result.get("steps", [])
    steps = []
    for step in full_steps[-24:]:
        steps.append(
            {
                "step": step.get("step"),
                "action": step.get("action"),
                "valid": step.get("valid"),
                "score": step.get("score"),
                "observation": compact(step.get("observation", ""), 320),
                "inventory": compact(step.get("inventory", ""), 180),
                "admissible_commands": list(step.get("admissible_commands", [])[:12]),
                "planner": compact(json.dumps(step.get("planner", {}), ensure_ascii=False), 360),
                "critic": compact(json.dumps(step.get("critic", {}), ensure_ascii=False), 360),
                "feedback": compact(step.get("feedback", ""), 500),
            }
        )
    failure_window = []
    if full_steps:
        tail = full_steps[-1]
        if not result.get("success") or not tail.get("done", False):
            failure_window = full_steps[max(0, len(full_steps) - 8) :]
    failure_trace = [
        {
            "step": step.get("step"),
            "action": step.get("action"),
            "valid": step.get("valid"),
            "score": step.get("score"),
            "feedback": compact(step.get("feedback", ""), 300),
        }
        for step in failure_window
    ]
    payload = {
        "game": result.get("game", ""),
        "objective": result.get("objective", ""),
        "success": result.get("success", False),
        "final_score": result.get("final_score", 0),
        "invalid_actions": result.get("invalid_actions", 0),
        "memory_hits": result.get("memory_hits", 0),
        "selected_history": result.get("selected_history", ""),
        "retrieved_insights": result.get("retrieved_insights", 0),
        "steps": steps,
        "failure_window": failure_trace,
    }
    return (
        "Curate this episode into long-term memory. Keep task-specific object names only when they are essential; "
        "prefer reusable TextWorld task strategies. Do not treat directions, rooms, or exact containers/surfaces from "
        "this episode as universal facts; rewrite them as conditional rules tied to the current observation or "
        "admissible command list. If the episode failed or ended with low score, explicitly identify "
        "the failure point, likely cause, repair strategy, and wasteful repeated attempts that future runs should avoid. "
        "Fill progress_state by tracing what each step changed: list completed_phases only when score rose, an object "
        "was obtained, or a barrier opened; set current_failure_stage to where progress stopped; populate "
        "unexplored_frontiers from admissible commands that were never tried (especially ones that open access or reach "
        "new areas) and from objects named in observations but never used; set next_recovery_focus to the single most "
        "valuable first move for a similar future task. Phrase insights as high-level advice and warnings, not as exact "
        "next actions.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_curation_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end >= start:
        raw = raw[start : end + 1]
    value = json.loads(raw)
    return normalize_curation(value)


def normalize_curation(value: dict[str, Any]) -> dict[str, Any]:
    task = value.get("task") if isinstance(value.get("task"), dict) else {}
    error_reflection = value.get("error_reflection") if isinstance(value.get("error_reflection"), dict) else {}
    insights = value.get("insights") if isinstance(value.get("insights"), list) else []
    clean_insights = []
    for item in insights:
        if not isinstance(item, dict):
            continue
        pattern = str(item.get("pattern", "")).strip()
        suggestion = str(item.get("suggestion") or item.get("lesson", "")).strip()
        if not pattern or not suggestion:
            continue
        clean_insights.append(
            {
                "pattern": pattern,
                "suggestion": sanitize_memory_text(suggestion),
                "lesson": sanitize_memory_text(suggestion),
                "failure_risk": sanitize_memory_text(str(item.get("failure_risk", "")).strip()),
                "preconditions": clean_string_list(item.get("preconditions", []), 8),
                "waste_patterns": clean_string_list(item.get("waste_patterns", []), 8),
                "scope": sanitize_memory_text(str(item.get("scope", "")).strip()),
                "retrieval_keywords": clean_string_list(item.get("retrieval_keywords", []), 8),
                "avoid": clean_string_list(item.get("avoid", []), 8),
            }
        )
    progress_state = value.get("progress_state") if isinstance(value.get("progress_state"), dict) else {}
    return {
        "task": {
            "summary": sanitize_memory_text(str(task.get("summary", "")).strip()),
            "reusable_strategy": sanitize_memory_text(str(task.get("reusable_strategy", "")).strip()),
            "failure_modes": [
                sanitize_memory_text(str(x).strip())
                for x in (task.get("failure_modes", []) if isinstance(task.get("failure_modes", []), list) else [])
                if str(x).strip()
            ][:8],
            "retrieval_keywords": clean_string_list(task.get("retrieval_keywords", []), 8),
        },
        "error_reflection": normalize_error_reflection(error_reflection),
        "progress_state": normalize_progress_state(progress_state),
        "insights": clean_insights[:2],
    }


def normalize_progress_state(value: dict[str, Any]) -> dict[str, Any]:
    """Normalize the GMemory-style structured progress block.

    Mirrors the key-step / failure-stage extraction in G-Memory's
    ``extract_true_traj`` and ``detect_mistakes`` prompts, but the content is
    LLM-derived from the real trajectory and stays task-agnostic.
    """
    if not isinstance(value, dict):
        value = {}
    return {
        "completed_phases": clean_string_list(value.get("completed_phases", []), 8),
        "current_failure_stage": sanitize_memory_text(str(value.get("current_failure_stage", "")).strip()),
        "missing_prerequisites": clean_string_list(value.get("missing_prerequisites", []), 8),
        "unexplored_frontiers": clean_string_list(value.get("unexplored_frontiers", []), 8),
        "next_recovery_focus": sanitize_memory_text(str(value.get("next_recovery_focus", "")).strip()),
        "wasteful_repeats": clean_string_list(value.get("wasteful_repeats", []), 8),
    }


def heuristic_curation(result: dict[str, Any], failed_actions: list[str]) -> dict[str, Any]:
    error_reflection = infer_error_reflection(result, failed_actions)
    waste_patterns = detect_waste_patterns(result)
    error_reflection["waste_steps"] = waste_patterns[:8]
    progress_state = heuristic_progress_state(result, waste_patterns)
    task = {
        "summary": reflection_text(result, failed_actions),
        "reusable_strategy": "Use the current objective and observations to identify required subgoals, satisfy prerequisites before dependent actions, choose only current admissible commands, and avoid repeating actions that do not change state or score.",
        "failure_modes": failure_modes(result, failed_actions),
        "retrieval_keywords": extract_retrieval_keywords(result, failed_actions),
    }
    insights = []
    if result.get("success"):
        insights.append(
            {
                "pattern": "successful TextWorld workflow",
                "suggestion": (
                    "Establish the objective and satisfy its prerequisites before dependent actions, because an action "
                    "can be admissible yet still fail the task when a required state change has not happened yet."
                ),
                "failure_risk": "Skipping objective or prerequisite checks can make later actions admissible but still fail to satisfy the task.",
                "preconditions": ["Objective-relevant instructions have been inspected", "Required objects/tools are available before dependent actions"],
                "waste_patterns": [],
                "scope": "TextWorld tasks",
                "retrieval_keywords": extract_retrieval_keywords(result, failed_actions),
                "avoid": [],
            }
        )
    if failed_actions:
        insights.append(
            {
                "pattern": "avoid repeated invalid TextWorld commands",
                "suggestion": (
                    "After a command is rejected, switch to diagnosis instead of retrying it, because repeating a "
                    "rejected command cannot change the parser state and only spends the step budget."
                ),
                "failure_risk": "Repeating rejected commands spends the step budget without changing state.",
                "preconditions": ["Parser feedback has been checked", "The next command appears in the current admissible command list"],
                "waste_patterns": ["Repeating the same invalid command in the same room/state"],
                "scope": "Any TextWorld parser rejection",
                "retrieval_keywords": ["invalid command", "parser rejection", "state mismatch"],
                "avoid": sorted(set(failed_actions)),
            }
        )
    if waste_patterns:
        insights.append(
            {
                "pattern": "avoid low-progress exploration loops",
                "suggestion": (
                    "Treat repeated low-progress actions as a cue to change workflow phase and try an untried frontier, "
                    "because navigation, inspection, or open/close loops consume the budget without advancing the objective."
                ),
                "failure_risk": "Navigation, inventory, examine, open/close, or take/drop loops can consume the episode before objective progress happens.",
                "preconditions": ["Recent actions are compared for repetition", "Score, observation, inventory, or objective state changed before repeating a low-value action"],
                "waste_patterns": waste_patterns,
                "scope": "Long-horizon TextWorld episodes",
                "retrieval_keywords": ["low progress loop", "navigation loop", "open close loop", "no score window"],
                "avoid": [],
            }
        )
    if not result.get("success") and progress_state.get("unexplored_frontiers"):
        insights.append(
            {
                "pattern": "systematically clear unexplored frontiers",
                "suggestion": (
                    "When progress stalls, prefer admissible commands that open access or reach new areas over re-inspecting "
                    "known state, because unmet objectives usually live behind frontiers the agent has not visited yet."
                ),
                "failure_risk": "Re-checking already-known rooms or objects leaves required objects undiscovered until the budget runs out.",
                "preconditions": ["Recently taken actions are tracked", "Some admissible commands have never been tried"],
                "waste_patterns": waste_patterns,
                "scope": "Long-horizon TextWorld episodes with unexplored frontiers",
                "retrieval_keywords": ["unexplored frontier", "systematic exploration", "new area", "open access"],
                "avoid": [],
            }
        )
    return {"task": task, "error_reflection": error_reflection, "progress_state": progress_state, "insights": insights[:2]}


def heuristic_progress_state(result: dict[str, Any], waste_patterns: list[str] | None = None) -> dict[str, Any]:
    """Task-agnostic approximation of GMemory key-step / failure-state extraction.

    Everything is derived from the recorded trajectory: score deltas mark completed
    phases, untried admissible commands mark unexplored frontiers, and repeated
    low-progress actions mark wasteful repeats. No task domain is assumed.
    """
    if waste_patterns is None:
        waste_patterns = detect_waste_patterns(result)
    steps = result.get("steps", [])
    completed = completed_phases_from_trajectory(result)
    frontiers = unexplored_frontiers_from_trajectory(result)
    final_score = int(result.get("final_score", 0) or 0)
    last = steps[-1] if steps else {}
    last_action = str(last.get("action", "")).strip()

    if result.get("success"):
        failure_stage = ""
        recovery = ""
    elif last_action:
        failure_stage = (
            f"Run ended at step {last.get('step', len(steps))} with score {final_score}; "
            f"last action {last_action!r} did not complete the objective."
        )
        recovery = (
            "Before repeating inspected or already-successful actions, try the untried admissible commands that open "
            "access or reach new areas."
            if frontiers
            else "Re-anchor on the objective, identify the next unmet prerequisite, and stop repeating no-progress actions."
        )
    else:
        failure_stage = "Run ended without a usable trajectory."
        recovery = "Inspect the current state and follow current admissible commands."

    return {
        "completed_phases": completed,
        "current_failure_stage": failure_stage,
        "missing_prerequisites": [],
        "unexplored_frontiers": frontiers,
        "next_recovery_focus": recovery,
        "wasteful_repeats": waste_patterns[:8],
    }


def completed_phases_from_trajectory(result: dict[str, Any]) -> list[str]:
    """Compress the trajectory into coarse phases marked by score increases."""
    phases: list[str] = []
    best = 0
    for step in result.get("steps", []):
        score = int(step.get("score", 0) or 0)
        if score > best:
            action = str(step.get("action", "")).strip().lower()
            verb = action.split(maxsplit=1)[0] if action else "an"
            phases.append(f"Reached score {score} at step {step.get('step')} via a '{verb}' action.")
            best = score
    return clean_string_list(phases, 8)


def unexplored_frontiers_from_trajectory(result: dict[str, Any]) -> list[str]:
    """Admissible commands never executed, prioritizing access/navigation verbs.

    Frontiers come straight from the episode's admissible command list, so they
    stay grounded in the allowed runtime information rather than any task prior.
    """
    steps = result.get("steps", [])
    if not steps:
        return []
    taken = {str(step.get("action", "")).strip().lower() for step in steps}
    last_admissible = [str(cmd).strip() for cmd in steps[-1].get("admissible_commands", []) if str(cmd).strip()]
    access: list[str] = []
    other: list[str] = []
    for cmd in last_admissible:
        lower = cmd.lower()
        if lower in taken or lower in {"look", "inventory"}:
            continue
        if lower.startswith(("go ", "open ", "unlock ", "enter ")):
            access.append(cmd)
        else:
            other.append(cmd)
    return clean_string_list(access + other, 6)


def reflection_text(result: dict[str, Any], failed: list[str]) -> str:
    if result.get("success"):
        return "Successful episode. Reuse the abstract strategy after checking current admissible commands."
    if failed:
        return "Episode was incomplete or failed; avoid repeated invalid commands: " + ", ".join(sorted(set(failed))[:8])
    error_reflection = infer_error_reflection(result, failed)
    if error_reflection.get("repair_strategy"):
        return (
            "Episode was incomplete. Failure point: "
            + error_reflection.get("failure_point", "")
            + " Repair: "
            + error_reflection.get("repair_strategy", "")
        )
    return "Incomplete episode. Re-check the current objective, inspect the state, check inventory if relevant, and follow admissible commands."


def normalize_error_reflection(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "failure_point": str(value.get("failure_point", "")).strip(),
        "likely_cause": str(value.get("likely_cause", "")).strip(),
        "repair_strategy": str(value.get("repair_strategy", "")).strip(),
        "avoid": clean_string_list(value.get("avoid", []), 8),
        "waste_steps": clean_string_list(value.get("waste_steps", []), 8),
    }


def failure_modes(result: dict[str, Any], failed_actions: list[str]) -> list[str]:
    modes = [f"Invalid action: {action}" for action in sorted(set(failed_actions))[:5]]
    error_reflection = infer_error_reflection(result, failed_actions)
    for key in ("failure_point", "likely_cause", "repair_strategy"):
        text = error_reflection.get(key, "")
        if text:
            modes.append(text)
    return modes[:8]


def infer_error_reflection(result: dict[str, Any], failed_actions: list[str]) -> dict[str, Any]:
    steps = result.get("steps", [])
    if result.get("success"):
        return {"failure_point": "", "likely_cause": "", "repair_strategy": "", "avoid": [], "waste_steps": []}

    last = steps[-1] if steps else {}
    feedback = str(last.get("feedback", ""))
    action = str(last.get("action", ""))
    lower_feedback = feedback.lower()
    avoid = sorted(set(failed_actions))

    if failed_actions:
        return {
            "failure_point": f"Command rejected near action {failed_actions[-1]!r}.",
            "likely_cause": "The action did not fit the current parser state or local context.",
            "repair_strategy": "After a rejected command, do not repeat it; inspect the current room, check inventory, or choose another current admissible command.",
            "avoid": avoid,
            "waste_steps": detect_waste_patterns(result)[:8],
        }
    if "burn" in lower_feedback or "inedible" in lower_feedback:
        return {
            "failure_point": f"Episode ended after action {action!r} with an irreversible bad outcome.",
            "likely_cause": "The agent applied an action before satisfying the required state or prerequisite for that action.",
            "repair_strategy": "Before repeating a terminal-risk action, compare it with the current objective, observation, inventory, and any explicit task instructions.",
            "avoid": [action] if action else [],
            "waste_steps": detect_waste_patterns(result)[:8],
        }
    if "lost" in lower_feedback or "game over" in lower_feedback:
        return {
            "failure_point": f"Episode terminated after action {action!r}.",
            "likely_cause": "The agent triggered a terminal wrong action before satisfying the required task state.",
            "repair_strategy": "Delay final or irreversible actions until the objective-relevant prerequisites are complete.",
            "avoid": [action] if action else [],
            "waste_steps": detect_waste_patterns(result)[:8],
        }
    if steps:
        return {
            "failure_point": f"Stopped before task completion after action {action!r}.",
            "likely_cause": "The agent did not finish all objective-relevant subgoals within the episode.",
            "repair_strategy": "Resume from the current objective: identify missing prerequisites first, then complete the next unfinished subgoal before attempting a final action.",
            "avoid": [],
            "waste_steps": detect_waste_patterns(result)[:8],
        }
    return {
        "failure_point": "Episode ended without useful progress.",
        "likely_cause": "No reliable trajectory was collected.",
        "repair_strategy": "Start by inspecting the current state, checking inventory if relevant, and following current admissible commands.",
        "avoid": [],
        "waste_steps": [],
    }


def detect_waste_patterns(result: dict[str, Any]) -> list[str]:
    steps = result.get("steps", [])
    actions = [str(step.get("action", "")).strip().lower() for step in steps if str(step.get("action", "")).strip()]
    scores = [int(step.get("score", 0) or 0) for step in steps]
    patterns: list[str] = []

    counts: dict[str, int] = {}
    for action in actions:
        counts[action] = counts.get(action, 0) + 1
    for action, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])):
        if count >= 3 and low_value_action(action):
            patterns.append(f"Repeated low-progress action {action!r} {count} times; do not treat it as progress.")

    opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}
    for left, right in zip(actions, actions[1:]):
        left_match = re.match(r"^go (north|south|east|west)$", left)
        right_match = re.match(r"^go (north|south|east|west)$", right)
        if left_match and right_match and opposite[left_match.group(1)] == right_match.group(1):
            patterns.append("Navigation ping-pong detected; stop alternating exits unless a new room objective is identified.")
            break

    toggles = [("open", "close"), ("take", "drop")]
    for action_a, action_b in zip(actions, actions[1:]):
        for verb_a, verb_b in toggles:
            object_a = action_object(action_a, verb_a)
            object_b = action_object(action_b, verb_b)
            if object_a and object_a == object_b:
                patterns.append(f"{verb_a}/{verb_b} loop on {object_a!r}; repeat only if it unlocks objective progress.")
                break

    if len(actions) >= 8 and scores and max(scores[-8:]) <= min(scores[-8:]):
        patterns.append("Long no-score window detected; re-anchor on the current objective instead of continuing similar exploration.")

    return clean_string_list(patterns, 8)


def extract_retrieval_keywords(result: dict[str, Any], failed_actions: list[str] | None = None) -> list[str]:
    """Summarize a trajectory into compact retrieval keys."""
    failed_actions = failed_actions or []
    chunks: list[str] = []
    for step in result.get("steps", []):
        chunks.append(str(step.get("action", "")))
        feedback = str(step.get("feedback", ""))
        if any(word in feedback.lower() for word in ["failed", "rejected", "invalid", "lost", "won", "score"]):
            chunks.append(feedback)
    chunks.extend(failed_actions)
    chunks.extend(detect_waste_patterns(result))
    text = " ".join(chunks).lower()

    phrases: list[str] = []
    for action in actions_from_result(result):
        verb = action.split(maxsplit=1)[0] if action else ""
        if verb and verb not in {"look", "inventory"}:
            phrases.append(verb)
    if "open/close loop" in text or ("open" in text and "close" in text):
        phrases.append("open close loop")
    if "navigation ping-pong" in text or re.search(r"\bgo\s+(north|south|east|west)\b", text):
        phrases.append("navigation loop")
    if "no-score" in text or "no score" in text:
        phrases.append("no score window")

    objects = []
    for action in actions_from_result(result):
        parts = action.split(maxsplit=1)
        if len(parts) != 2 or parts[0] in {"look", "inventory"}:
            continue
        obj = re.sub(r"\s+(?:with|from|on|into|in|to|at|using).*$", "", parts[1]).strip()
        if obj:
            objects.append(obj)
    stop_objects = {"it", "inventory", "look"}
    for obj in objects:
        obj = re.sub(r"\s+(?:with|from|on|into).*$", "", obj).strip()
        if obj and obj not in stop_objects:
            phrases.append(obj)

    return clean_string_list(phrases, 8)


def low_value_action(action: str) -> bool:
    return action in {"inventory", "look"} or action.startswith(("examine ", "open ", "close ", "go "))


def actions_from_result(result: dict[str, Any]) -> list[str]:
    return [str(step.get("action", "")).strip().lower() for step in result.get("steps", []) if str(step.get("action", "")).strip()]


def action_object(action: str, verb: str) -> str:
    prefix = verb + " "
    if not action.startswith(prefix):
        return ""
    obj = action[len(prefix) :]
    if verb == "take" and " from " in obj:
        obj = obj.split(" from ", 1)[0]
    return obj.strip()


def clean_string_list(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x).strip() for x in value if str(x).strip()][:limit]


def sanitize_memory_text(text: str) -> str:
    """Remove brittle map/topology details from curated long-term memory."""
    if not text:
        return ""
    clean = re.sub(r"\s+", " ", text).strip()
    # Replace hard-coded room-direction traces with conditional wording.
    clean = re.sub(
        r"\b(go|move)\s+(north|south|east|west)\b",
        "relocate based on current admissible exits",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"\b([A-Za-z][A-Za-z -]{1,40})\s+\([^)]*\)",
        r"\1",
        clean,
        flags=re.IGNORECASE,
    )
    return clean[:1200]
