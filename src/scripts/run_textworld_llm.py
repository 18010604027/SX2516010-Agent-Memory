from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import textworld
from textworld import EnvInfos

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textworld_llm.client import ChatLLM, LLMConfig
from textworld_llm.activation import MEMORY_ACTIVATOR_SYSTEM_PROMPT, build_activation_prompt, heuristic_activation, parse_activation_json
from textworld_llm.curation import MEMORY_CURATOR_SYSTEM_PROMPT, build_curation_prompt, heuristic_curation, parse_curation_json
from textworld_llm.memory import JsonMemory, memory_dir_has_state
from textworld_llm.multiagent import (
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    build_critic_prompt,
    build_planner_prompt,
    heuristic_critic,
    heuristic_planner,
    memory_avoid_replacement,
    parse_critic_json,
    parse_planner_json,
    project_memory_to_roles,
    render_multiagent_context,
    summarize_recent_progress,
)
from textworld_llm.prompting import SYSTEM_PROMPT, compact, normalize_action, parse_action, render_prompt
from textworld_llm.validation import action_was_accepted


MEMORY_SELECTOR_SYSTEM_PROMPT = """You select one historical memory reference for a TextWorld agent.

Given the current task and several candidate history summaries, choose exactly one
history that is most useful as a reference. Do not choose a history only because
it shares generic words. Prefer matching objective structure, required objects/tools,
failure risks, or recovery patterns. Never ask the agent to copy
room directions or full action sequences from history.

Return only JSON:
{
  "selected_id": "H0",
  "selection_reason": "...",
  "usable_reference": "..."
}
"""


ROLE_PROJECTOR_SYSTEM_PROMPT = """You project retrieved memory into role-specific briefs for a multi-agent TextWorld system.

Use the given memory as HIGH-LEVEL, GENERAL guidance — not as a replay script or procedural checklist.
Do NOT mention specific in-game items, room names, or object names from memory. Extract only the general
strategy principle (e.g. "when stuck in a loop, try untried actions" not "go back to the kitchen").

CRITICAL: All constraints must be SOFT and CONDITIONAL, not absolute prohibitions.
- Good: "Prefer checking available task-completing actions before exploring new rooms."
- Bad: "Do not explore before reading the cookbook."
The agent must retain FULL FREEDOM to explore. Memory is a hint, not a hard lock.

Preserve warnings about wasted steps, repeated actions, and missing prerequisites as advisory suggestions.
Return only JSON:
{
  "planner": {"key_points": ["..."], "constraints": ["..."], "avoid": ["..."]},
  "actor": {"key_points": ["..."], "constraints": ["..."], "avoid": ["..."]},
  "critic": {"key_points": ["..."], "constraints": ["..."], "avoid": ["..."]}
}
"""


def select_episode_memories(
    objective: str,
    observation: str,
    inventory: str,
    memories: list[dict],
    llm: ChatLLM,
) -> tuple[list[dict], dict]:
    """Keep all insights but select at most one full historical reference."""
    insights = [item for item in memories if item.get("kind") == "insight"]
    history = [item for item in memories if item.get("kind") in {"task", "failure", "episode"}]
    if not history:
        return insights, {
            "selected_id": "",
            "selected_game": "",
            "selection_reason": "No historical task/failure candidate was retrieved.",
            "usable_reference": "",
            "selector": "none",
            "candidate_count": 0,
        }

    candidates = []
    for index, item in enumerate(history[:6]):
        candidates.append(
            {
                "id": f"H{index}",
                "kind": item.get("kind", ""),
                "game": item.get("game", ""),
                "success": item.get("success", False),
                "score": item.get("final_score", 0),
                "retrieval_score": item.get("retrieval_score", 0),
                "retrieval_reason": item.get("retrieval_reason", ""),
                "keywords": item.get("retrieval_terms", []),
                "summary": item.get("reflection", ""),
                "strategy": item.get("reusable_strategy", ""),
                "failure": item.get("likely_cause", ""),
                "repair": item.get("repair_strategy", ""),
                "waste": item.get("waste_steps", [])[:4],
            }
        )
    selection = select_history_with_llm(objective, observation, inventory, candidates, llm)
    selected_id = selection.get("selected_id", "")
    selected_index = next((i for i, c in enumerate(candidates) if c["id"] == selected_id), None)
    if selected_index is None:
        selected_index = 0
        selection = {
            "selected_id": "H0",
            "selection_reason": "Fallback selected the highest-ranked graph candidate.",
            "usable_reference": compact(history[0].get("repair_strategy") or history[0].get("reusable_strategy") or history[0].get("reflection", ""), 500),
            "selector": "heuristic_fallback",
            "selector_error": selection.get("selector_error", ""),
        }
    selected = {
        **history[selected_index],
        "selected_history": True,
        "selection_reason": selection.get("selection_reason", ""),
        "usable_reference": selection.get("usable_reference", ""),
    }
    selection["selected_game"] = selected.get("game", "")
    selection["candidate_count"] = len(candidates)
    return [selected] + insights, selection


def select_history_with_llm(
    objective: str,
    observation: str,
    inventory: str,
    candidates: list[dict],
    llm: ChatLLM,
) -> dict:
    payload = {
        "current_task": {
            "objective": compact(objective, 500),
            "observation": compact(observation, 900),
            "inventory": compact(inventory, 400),
        },
        "candidate_histories": candidates,
        "instruction": "Choose exactly one candidate id from the list. If all candidates are weak, choose the least harmful one and explain the limitation. Do not choose based only on generic words.",
    }
    try:
        raw = llm.complete(MEMORY_SELECTOR_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), max_tokens=2048)
        parsed = parse_selector_json(raw)
        parsed["selector"] = "llm"
        parsed["raw_output"] = compact(raw, 1000)
        return parsed
    except Exception as exc:
        return {"selected_id": "", "selector": "heuristic_fallback", "selector_error": f"{type(exc).__name__}: {exc}"}


def parse_selector_json(text: str) -> dict:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end >= start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    selected = data.get("selected_id")
    if selected is None or str(selected).lower() == "null":
        selected = ""
    return {
        "selected_id": str(selected).strip(),
        "selection_reason": str(data.get("selection_reason", "")).strip(),
        "usable_reference": str(data.get("usable_reference", "")).strip(),
    }


def project_memory_to_roles_with_llm(objective: str, memories: list[dict], llm: ChatLLM) -> tuple[dict, str | None, str | None]:
    fallback = project_memory_to_roles(objective, memories)
    if not memories:
        return {}, None, None
    payload = {
        "objective": compact(objective, 800),
        "retrieved_memory": [compact_role_memory(item) for item in memories[:8]],
        "instruction": (
            "Create role briefs for Planner, Actor, and Critic. Phrase every item as task-level advice, "
            "constraint, or warning. Do not prescribe a fixed next action unless it appears as a conditional "
            "warning from memory."
        ),
    }
    try:
        raw = llm.complete(ROLE_PROJECTOR_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), max_tokens=3072)
        parsed = parse_role_projection_json(raw, fallback, objective)
        return parsed, raw, None
    except Exception as exc:
        return fallback, None, f"{type(exc).__name__}: {exc}"


def compact_role_memory(item: dict) -> dict:
    fields = [
        "kind",
        "objective",
        "success",
        "reflection",
        "reusable_strategy",
        "failure_modes",
        "failure_point",
        "likely_cause",
        "repair_strategy",
        "waste_steps",
        "completed_phases",
        "current_failure_stage",
        "missing_prerequisites",
        "unexplored_frontiers",
        "next_recovery_focus",
        "wasteful_repeats",
        "pattern",
        "suggestion",
        "failure_risk",
        "preconditions",
        "waste_patterns",
        # NOTE: "avoid" intentionally omitted — raw "Do not X" items are too rigid
        # and cause over-constraining; the softened ROLE_PROJECTOR_SYSTEM_PROMPT
        # derives equivalent guidance from the other fields in a conditional form.
        "usable_reference",
        "selection_reason",
    ]
    return {field: item.get(field) for field in fields if item.get(field) not in (None, "", [])}


def parse_role_projection_json(text: str, fallback: dict, objective: str) -> dict:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end >= start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    projected = {}
    for role in ("planner", "actor", "critic"):
        base = fallback.get(role, {})
        value = data.get(role) if isinstance(data.get(role), dict) else {}
        projected[role] = {
            **base,
            "kind": "role_brief",
            "role": role,
            "goal_focus": base.get("goal_focus") or compact(objective, 260),
            "key_points": clean_role_list(value.get("key_points", base.get("key_points", [])), 6),
            "constraints": clean_role_list(value.get("constraints", base.get("constraints", [])), 6),
            "avoid": clean_role_list(value.get("avoid", base.get("avoid", [])), 8),
        }
    return projected


def clean_role_list(value: object, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [compact(str(item).strip(), 360) for item in value if str(item).strip()][:limit]


def run_episode(
    game_path: Path,
    llm: ChatLLM,
    memory: JsonMemory,
    max_steps: int,
    memory_curator: str = "llm",
    memory_activator: str = "llm",
    use_structured_task_guidance: bool = False,
    multi_agent: bool = False,
    planner_mode: str = "llm",
    critic_mode: str = "llm",
    read_only_memory: bool = False,
    trace_steps: bool = False,
) -> dict:
    infos = EnvInfos(objective=True, description=True, inventory=True, admissible_commands=True)
    env = textworld.start(str(game_path), request_infos=infos)
    steps = []
    transcript: list[dict[str, str]] = []
    final_score = 0
    success = False
    objective = ""
    error = None
    memory_hits_total = 0
    episode_memories: list[dict] = []
    memory_selection: dict = {}
    role_briefs: dict = {}
    role_projection_output = None
    role_projection_error = None

    try:
        state = env.reset()
        objective = getattr(state, "objective", "") or objective
        retrieval_started = time.perf_counter()
        retrieved_memories = memory.retrieve_task_memory(
            objective,
            state.feedback or getattr(state, "description", ""),
            getattr(state, "inventory", ""),
            limit=8,
        )
        episode_memories, memory_selection = select_episode_memories(
            objective,
            state.feedback or getattr(state, "description", ""),
            getattr(state, "inventory", ""),
            retrieved_memories,
            llm,
        )
        role_briefs, role_projection_output, role_projection_error = project_memory_to_roles_with_llm(
            objective,
            episode_memories,
            llm,
        )
        retrieval_elapsed_s = time.perf_counter() - retrieval_started
        memory_hits_total = len(episode_memories)
        if trace_steps:
            print(f"\n=== LIVE EPISODE: {game_path} ===", flush=True)
            print(f"Objective: {compact(objective, 500)}", flush=True)
            print(
                f"Memory retrieval: hits={len(episode_memories)} "
                f"kinds={[item.get('kind', '') for item in episode_memories]} "
                f"selected={memory_selection.get('selected_id', '') or 'none'} "
                f"elapsed_s={retrieval_elapsed_s:.2f}",
                flush=True,
            )
            if memory_selection.get("usable_reference"):
                print(f"Selected memory note: {compact(memory_selection.get('usable_reference', ''), 500)}", flush=True)
            if role_briefs:
                actor_points = "; ".join(role_briefs.get("actor", {}).get("key_points", [])[:3])
                critic_points = "; ".join(role_briefs.get("critic", {}).get("key_points", [])[:3])
                print(f"Actor memory brief: {compact(actor_points, 700)}", flush=True)
                print(f"Critic memory brief: {compact(critic_points, 700)}", flush=True)
        for step_index in range(1, max_steps + 1):
            observation = state.feedback or getattr(state, "description", "")
            inventory = getattr(state, "inventory", "")
            objective = getattr(state, "objective", "") or objective
            admissible = list(getattr(state, "admissible_commands", []) or [])
            memories = episode_memories
            prompt_memories = [role_briefs["actor"]] if role_briefs else list(episode_memories)
            episode_progress = summarize_recent_progress(transcript, inventory, admissible)
            prompt_memories = list(prompt_memories) + [episode_progress]
            activation_error = None
            activation_output = None
            structured_task_guidance = None
            working_memory = None
            planner_output = None
            planner_raw_output = None
            planner_error = None
            if multi_agent:
                planner_output, planner_raw_output, planner_error = plan_next_action(
                    objective,
                    observation,
                    inventory,
                    admissible,
                    working_memory,
                    role_briefs.get("planner") if role_briefs else None,
                    structured_task_guidance,
                    transcript,
                    llm,
                    planner_mode,
                )
                prompt_memories = list(prompt_memories)
                prompt_memories.append(render_multiagent_context(planner_output))
            prompt = render_prompt(
                objective,
                observation,
                inventory,
                admissible,
                transcript,
                prompt_memories,
                structured_task_guidance=structured_task_guidance,
            )

            started = time.perf_counter()
            output = llm.complete(SYSTEM_PROMPT, prompt)
            action = normalize_action(parse_action(output), admissible)
            guard_reason = None
            critic_output = None
            critic_raw_output = None
            critic_error = None
            if multi_agent:
                critic_output, critic_raw_output, critic_error = critique_action(
                    objective,
                    observation,
                    inventory,
                    admissible,
                    working_memory,
                    role_briefs.get("critic") if role_briefs else None,
                    structured_task_guidance,
                    transcript,
                    planner_output,
                    action,
                    output,
                    llm,
                    critic_mode,
                )
                action = critic_output.get("final_action", action)
                if critic_output.get("reason"):
                    guard_reason = critic_output["reason"] if critic_output.get("approved") is False else guard_reason
            action_in_admissible = action in admissible if admissible else True
            next_state, score, done = env.step(action)
            valid = action_was_accepted(action, admissible, next_state.feedback or "")

            record = {
                "step": step_index,
                "observation": compact(observation, 2400),
                "inventory": compact(inventory, 900),
                "admissible_commands": admissible,
                "memory_hits": len(memories),
                "retrieved_insights": sum(1 for item in memories if item.get("kind") == "insight"),
                "selected_history": memory_selection.get("selected_id", ""),
                "selected_history_game": memory_selection.get("selected_game", ""),
                "memory_selection": memory_selection,
                "memory_retrieval_s": round(retrieval_elapsed_s, 6),
                "memory_scope": "task_once",
                "memory_kinds": [item.get("kind", "") for item in memories],
                "role_briefs": role_briefs,
                "role_projection_output": role_projection_output,
                "role_projection_error": role_projection_error,
                "memory_activation": prompt_memories[0] if prompt_memories and prompt_memories[0].get("kind") == "working" else None,
                "memory_activation_error": activation_error,
                "memory_activation_output": activation_output,
                "planner": planner_output,
                "planner_output": planner_raw_output,
                "planner_error": planner_error,
                "critic": critic_output,
                "critic_output": critic_raw_output,
                "critic_error": critic_error,
                "action_guard": guard_reason,
                "structured_task_guidance": structured_task_guidance,
                "llm_output": output,
                "action": action,
                "action_in_admissible": bool(action_in_admissible),
                "valid": bool(valid),
                "feedback": compact(next_state.feedback, 2400),
                "score": int(score),
                "done": bool(done),
                "elapsed_s": round(time.perf_counter() - started, 3),
            }
            if trace_steps:
                planner_action = (planner_output or {}).get("candidate_action", "") if planner_output else ""
                critic_reason = (critic_output or {}).get("reason", "") if critic_output else ""
                print(f"\n[step {step_index}]", flush=True)
                print(f"Observation: {compact(observation, 500)}", flush=True)
                print(f"Admissible sample: {', '.join(admissible[:10])}", flush=True)
                if planner_action:
                    print(f"Planner candidate: {planner_action}", flush=True)
                if guard_reason or critic_reason:
                    print(f"Critic: {compact(guard_reason or critic_reason, 500)}", flush=True)
                print(f"LLM action: {action}", flush=True)
                print(f"Feedback: {compact(next_state.feedback or '', 500)}", flush=True)
                print(f"Score: {int(score)} done={bool(done)} valid={bool(valid)}", flush=True)
            steps.append(record)
            if not read_only_memory:
                memory.append_step({"game": str(game_path), "objective": objective, **record})
            transcript.append(
                {
                    "step": str(step_index),
                    "action": action,
                    "valid": str(bool(valid)),
                    "feedback": next_state.feedback or "",
                }
            )
            state = next_state
            final_score = int(score)
            if done:
                feedback = (next_state.feedback or "").lower()
                success = bool(getattr(next_state, "won", False)) or ("*** you won" in feedback)
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        env.close()

    result = {
        "game": str(game_path),
        "objective": objective,
        "llm_model": getattr(getattr(llm, "config", None), "model", ""),
        "llm_reasoning": bool(getattr(getattr(llm, "config", None), "reasoning", False)),
        "success": success,
        "final_score": final_score,
        "max_steps": max_steps,
        "memory_hits": memory_hits_total,
        "retrieved_insights": sum(1 for item in episode_memories if item.get("kind") == "insight"),
        "used_insights": [
            {
                "pattern": item.get("pattern", ""),
                "retrieval_reason": item.get("retrieval_reason", ""),
                "retrieval_seed_tasks": item.get("retrieval_seed_tasks", []),
                "retrieval_score": item.get("retrieval_score", 0),
            }
            for item in episode_memories
            if item.get("kind") == "insight"
        ],
        "selected_history": memory_selection.get("selected_id", "") if "memory_selection" in locals() else "",
        "invalid_actions": sum(1 for s in steps if not s["valid"]),
        "error": error,
        "steps": steps,
    }
    curation = None
    if memory.mode == "hgmem" and not read_only_memory:
        curation = curate_memory(result, llm, memory_curator)
    if not read_only_memory:
        memory.update_after_episode(result, curation=curation)
    return result


def activate_memory(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    memories: list[dict],
    llm: ChatLLM,
    mode: str,
) -> tuple[dict, str | None, str | None]:
    fallback = heuristic_activation(objective, observation, inventory, admissible, memories)
    if mode == "heuristic":
        return fallback, None, None

    try:
        output = llm.complete(
            MEMORY_ACTIVATOR_SYSTEM_PROMPT,
            build_activation_prompt(objective, observation, inventory, admissible, memories),
            max_tokens=2048,
        )
        return parse_activation_json(output, admissible), output, None
    except Exception as exc:
        return fallback, None, f"{type(exc).__name__}: {exc}"


def plan_next_action(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    working_memory: dict | None,
    role_brief: dict | None,
    structured_task_guidance: dict | None,
    transcript: list[dict[str, str]],
    llm: ChatLLM,
    mode: str,
) -> tuple[dict, str | None, str | None]:
    fallback = heuristic_planner(objective, admissible, working_memory, structured_task_guidance, role_brief)
    if mode == "heuristic":
        return fallback, None, None
    try:
        output = llm.complete(
            PLANNER_SYSTEM_PROMPT,
            build_planner_prompt(objective, observation, inventory, admissible, working_memory, role_brief, structured_task_guidance, transcript),
            max_tokens=2048,
        )
        return parse_planner_json(output, admissible), output, None
    except Exception as exc:
        return fallback, None, f"{type(exc).__name__}: {exc}"


def critique_action(
    objective: str,
    observation: str,
    inventory: str,
    admissible: list[str],
    working_memory: dict | None,
    role_brief: dict | None,
    structured_task_guidance: dict | None,
    transcript: list[dict[str, str]],
    planner_output: dict | None,
    actor_action: str,
    actor_output: str,
    llm: ChatLLM,
    mode: str,
) -> tuple[dict, str | None, str | None]:
    fallback = heuristic_critic(
        admissible,
        transcript,
        planner_output,
        actor_action,
        structured_task_guidance,
        actor_output,
        inventory,
        role_brief,
        observation,
    )
    if mode == "heuristic":
        return fallback, None, None
    try:
        output = llm.complete(
            CRITIC_SYSTEM_PROMPT,
            build_critic_prompt(
                objective,
                observation,
                inventory,
                admissible,
                working_memory,
                role_brief,
                structured_task_guidance,
                transcript,
                planner_output,
                actor_action,
            ),
            max_tokens=2048,
        )
        parsed = parse_critic_json(output, admissible, actor_action)
        replacement = memory_avoid_replacement(
            parsed.get("final_action", ""),
            admissible,
            role_brief,
            (structured_task_guidance or {}).get("recommended_action", ""),
            (planner_output or {}).get("candidate_action", "") if planner_output else "",
        )
        if replacement:
            parsed = {
                **parsed,
                "approved": False,
                "final_action": replacement,
                "reason": "Memory marks the proposed action as a known failure; replaced with a current admissible alternative.",
            }
        return parsed, output, None
    except Exception as exc:
        return fallback, None, f"{type(exc).__name__}: {exc}"


def curate_memory(result: dict, llm: ChatLLM, mode: str) -> dict:
    failed_actions = [s["action"] for s in result["steps"] if not s["valid"]]
    fallback = heuristic_curation(result, failed_actions)
    if mode == "heuristic":
        result["memory_curation_error"] = None
        return fallback

    try:
        output = llm.complete(MEMORY_CURATOR_SYSTEM_PROMPT, build_curation_prompt(result), max_tokens=4096)
        curation = parse_curation_json(output)
        result["memory_curation_error"] = None
        result["memory_curation_output"] = output
        return curation
    except Exception as exc:
        result["memory_curation_error"] = f"{type(exc).__name__}: {exc}"
        return fallback


def expand_games(patterns: list[str]) -> list[Path]:
    games: list[Path] = []
    for pattern in patterns:
        games.extend(sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[") else [Path(pattern)])
    return [path for path in games if path.exists()]


def make_llm(args: argparse.Namespace) -> ChatLLM:
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key and args.deepseek_key_file:
        api_key = Path(args.deepseek_key_file).read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit("No API key configured. Pass --api-key, OPENAI_API_KEY, or --deepseek-key-file.")
    return ChatLLM(
        LLMConfig(
            model=args.thinking_model if args.thinking else args.model,
            base_url=args.base_url,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning=args.thinking or "reasoner" in (args.model or "").lower(),
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real TextWorld .z8 games with a real LLM agent.")
    parser.add_argument("--agent", choices=["react", "flat", "hgmem", "magmem"], default="react")
    parser.add_argument("--games", nargs="+", required=True)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-dir", type=Path, default=Path("real_memory"))
    parser.add_argument(
        "--reuse-memory",
        action="store_true",
        help="Allow flat/hgmem runs to start from an existing non-empty memory directory.",
    )
    parser.add_argument(
        "--read-only-memory",
        action="store_true",
        help="Retrieve from memory but do not write test trajectories, episodes, insights, or error reflections back to the memory directory.",
    )
    parser.add_argument(
        "--memory-curator",
        choices=["llm", "heuristic"],
        default="llm",
        help="How hgmem turns completed trajectories into task and insight memory.",
    )
    parser.add_argument(
        "--memory-activator",
        choices=["llm", "heuristic"],
        default="llm",
        help="How hgmem converts retrieved external memory into per-step internal working memory.",
    )
    parser.add_argument(
        "--planner-agent",
        choices=["llm", "heuristic"],
        default="llm",
        help="How magmem Planner Agent proposes the next action.",
    )
    parser.add_argument(
        "--critic-agent",
        choices=["llm", "heuristic"],
        default="llm",
        help="How magmem Critic Agent reviews the Actor Agent action.",
    )
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "deepseek-chat"))
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Use a reasoning model for stronger hidden thinking; for DeepSeek this switches to --thinking-model.",
    )
    parser.add_argument("--thinking-model", default=os.getenv("OPENAI_THINKING_MODEL", "deepseek-reasoner"))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--deepseek-key-file", default=".secrets/deepseek_api_key.txt")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--trace-steps",
        action="store_true",
        help="Print a live per-step trace for video demos: memory retrieval, role briefs, actions, critic checks, feedback, and score.",
    )
    args = parser.parse_args()

    games = expand_games(args.games)
    if not games:
        raise SystemExit("No game files found.")
    memory_mode = "hgmem" if args.agent == "magmem" else args.agent
    if memory_mode != "react" and memory_dir_has_state(args.memory_dir) and not args.reuse_memory:
        raise SystemExit(
            f"Memory directory already contains state: {args.memory_dir}. "
            "Use a fresh --memory-dir for a clean evaluation, or pass --reuse-memory intentionally."
        )

    llm = make_llm(args)
    memory = JsonMemory(args.memory_dir, mode=memory_mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for game in games:
            result = run_episode(
                game,
                llm,
                memory,
                args.max_steps,
                memory_curator=args.memory_curator,
                memory_activator=args.memory_activator,
                use_structured_task_guidance=False,
                multi_agent=args.agent == "magmem",
                planner_mode=args.planner_agent,
                critic_mode=args.critic_agent,
                read_only_memory=args.read_only_memory,
                trace_steps=args.trace_steps,
            )
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                f"{game}: success={result['success']} score={result['final_score']} "
                f"steps={len(result['steps'])} invalid={result['invalid_actions']} "
                f"memory_hits={result['memory_hits']} error={result['error']}"
            )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
