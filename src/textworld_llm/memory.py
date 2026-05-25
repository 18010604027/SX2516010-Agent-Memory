from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from textworld_llm.curation import heuristic_curation


STATE_FILES = ("episodes.json", "insights.json", "insight_ops.json", "queries.json", "trajectory.jsonl")


class JsonMemory:
    """Lightweight JSON memory used by real TextWorld LLM experiments."""

    def __init__(self, root: Path, mode: str) -> None:
        self.root = root
        self.mode = mode
        self.root.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.root / "episodes.json"
        self.insights_path = self.root / "insights.json"
        self.queries_path = self.root / "queries.json"
        self.insight_ops_path = self.root / "insight_ops.json"
        self.trajectory_path = self.root / "trajectory.jsonl"
        self._ensure(self.episodes_path, [])
        self._ensure(self.insights_path, [])
        self._ensure(self.insight_ops_path, [])
        self._ensure(self.queries_path, [])

    def retrieve(self, objective: str, observation: str, inventory: str, limit: int = 3) -> list[dict[str, Any]]:
        if self.mode == "react":
            return []

        query = terms(" ".join([objective, observation, inventory]))

        if self.mode == "flat":
            candidates: list[tuple[float, dict[str, Any]]] = []
            for item in self._read(self.episodes_path):
                if not item.get("success", False):
                    continue
                blob = " ".join(
                    [
                        item.get("objective", ""),
                        " ".join(item.get("useful_actions", [])),
                        " ".join(item.get("failed_actions", [])),
                        item.get("reflection", ""),
                    ]
                )
                candidates.append((jaccard(query, terms(blob)), {"kind": "episode", **item}))
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            return [item for score, item in candidates[:limit] if score > 0]

        if self.mode == "hgmem":
            return self._retrieve_hgmem(query, limit)

        return []

    def retrieve_task_memory(
        self,
        objective: str,
        observation: str = "",
        inventory: str = "",
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve stable task-level memory once per episode.

        This follows the G-Memory usage pattern more closely than state-level
        retrieval: task summaries, failure reflections, and insights guide the
        overall workflow, while low-level interaction traces are reserved for
        post-episode curation instead of per-step action suggestions.
        """
        if self.mode == "react":
            return []
        query = terms(objective)
        if self.mode == "flat":
            return self.retrieve(objective, "", "", limit=limit)
        if self.mode == "hgmem":
            return self._retrieve_hgmem(query, limit, include_interactions=False)
        return []

    def _retrieve_hgmem(self, query: set[str], limit: int, include_interactions: bool = True) -> list[dict[str, Any]]:
        interaction_candidates: list[tuple[float, dict[str, Any]]] = []
        if include_interactions:
            for item in self._read(self.queries_path):
                blob = " ".join(
                    [
                        item.get("observation", ""),
                        item.get("inventory", ""),
                        item.get("outcome", ""),
                    ]
                )
                interaction_candidates.append(
                    (
                        jaccard(query, terms(blob)),
                        {
                            "kind": "interaction",
                            "objective": item.get("objective", ""),
                            "action": item.get("action", ""),
                            "observation": item.get("observation", ""),
                            "inventory": item.get("inventory", ""),
                            "outcome": item.get("outcome", ""),
                        },
                    )
                )

        task_candidates: list[tuple[float, dict[str, Any]]] = []
        failure_candidates: list[tuple[float, dict[str, Any]]] = []
        for item in self._read(self.episodes_path):
            blob = " ".join(
                [
                    item.get("objective", ""),
                    item.get("reflection", ""),
                    item.get("failure_point", ""),
                    item.get("likely_cause", ""),
                    item.get("repair_strategy", ""),
                    " ".join(item.get("failed_actions", [])),
                    " ".join(item.get("waste_steps", [])),
                    " ".join(item.get("retrieval_keywords", [])),
                ]
            )
            score = jaccard(query, terms(blob))
            candidate = (
                score,
                {
                    "kind": "task" if item.get("success", False) else "failure",
                    "retrieval_score": round(score, 4),
                    "retrieval_terms": item.get("retrieval_keywords", []),
                    "game": item.get("game", ""),
                    "objective": item.get("objective", ""),
                    "success": item.get("success", False),
                    "final_score": item.get("final_score", 0),
                    "failed_actions": item.get("failed_actions", []),
                    "reflection": item.get("reflection", ""),
                    "reusable_strategy": item.get("reusable_strategy", ""),
                    "failure_modes": item.get("failure_modes", []),
                    "failure_point": item.get("failure_point", ""),
                    "likely_cause": item.get("likely_cause", ""),
                    "repair_strategy": item.get("repair_strategy", ""),
                    "avoid": item.get("avoid", []),
                    "waste_steps": item.get("waste_steps", []),
                    "completed_phases": item.get("completed_phases", []),
                    "current_failure_stage": item.get("current_failure_stage", ""),
                    "missing_prerequisites": item.get("missing_prerequisites", []),
                    "unexplored_frontiers": item.get("unexplored_frontiers", []),
                    "next_recovery_focus": item.get("next_recovery_focus", ""),
                    "wasteful_repeats": item.get("wasteful_repeats", []),
                },
            )
            if item.get("success", False):
                task_candidates.append(candidate)
            else:
                failure_candidates.append(candidate)

        interaction_candidates.sort(key=lambda pair: pair[0], reverse=True)
        task_candidates.sort(key=lambda pair: pair[0], reverse=True)
        failure_candidates.sort(key=lambda pair: pair[0], reverse=True)

        task_results = select_task_nodes(task_candidates, failure_candidates, limit=max(1, limit // 2))
        insight_results = retrieve_insights_for_tasks(self._read(self.insights_path), task_results, limit=max(1, limit - len(task_results)))
        results = task_results + insight_results
        if include_interactions:
            for score, item in interaction_candidates:
                if score >= 0.15:
                    item["retrieval_score"] = round(score, 4)
                    item["retrieval_reason"] = "state interaction seed"
                    return [item] + results[: max(0, limit - 1)]
        return results

    def append_step(self, record: dict[str, Any]) -> None:
        if self.mode == "react":
            return
        with self.trajectory_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def update_after_episode(self, result: dict[str, Any], curation: dict[str, Any] | None = None) -> None:
        if self.mode == "react":
            return

        steps = result["steps"]
        failed_actions = [s["action"] for s in steps if not s["valid"]]
        if curation is None:
            curation = heuristic_curation(result, failed_actions)
        task_memory = curation.get("task", {})
        error_reflection = curation.get("error_reflection", {})
        progress_state = curation.get("progress_state", {}) if isinstance(curation.get("progress_state"), dict) else {}
        episode_memory = {
            "game": result["game"],
            "objective": result["objective"],
            "success": result["success"],
            "final_score": result["final_score"],
            "useful_actions": [s["action"] for s in steps if s["valid"]][-12:],
            "failed_actions": sorted(set(failed_actions)),
            "reflection": task_memory.get("summary") or reflection_text(result, failed_actions),
            "reusable_strategy": task_memory.get("reusable_strategy", ""),
            "failure_modes": task_memory.get("failure_modes", []),
            "retrieval_keywords": task_memory.get("retrieval_keywords", []),
            "failure_point": error_reflection.get("failure_point", ""),
            "likely_cause": error_reflection.get("likely_cause", ""),
            "repair_strategy": error_reflection.get("repair_strategy", ""),
            "avoid": error_reflection.get("avoid", []),
            "waste_steps": error_reflection.get("waste_steps", []),
            "completed_phases": progress_state.get("completed_phases", []),
            "current_failure_stage": progress_state.get("current_failure_stage", ""),
            "missing_prerequisites": progress_state.get("missing_prerequisites", []),
            "unexplored_frontiers": progress_state.get("unexplored_frontiers", []),
            "next_recovery_focus": progress_state.get("next_recovery_focus", ""),
            "wasteful_repeats": progress_state.get("wasteful_repeats", []),
        }
        episodes = [e for e in self._read(self.episodes_path) if e.get("game") != result["game"]]
        episodes.append(episode_memory)
        self._write(self.episodes_path, episodes)

        if self.mode == "hgmem":
            self._backward_used_insights(result)
            self._update_queries(result)
            self._update_insights(result, curation)

    def _update_queries(self, result: dict[str, Any]) -> None:
        queries = self._read(self.queries_path)
        for step in result["steps"][-8:]:
            queries.append(
                {
                    "game": result["game"],
                    "objective": result.get("objective", ""),
                    "action": step.get("action", ""),
                    "observation": compact_text(step.get("observation", ""), 260),
                    "inventory": compact_text(step.get("inventory", ""), 180),
                    "outcome": compact_text(step.get("feedback", ""), 260),
                    "valid": bool(step.get("valid", False)),
                }
            )
        self._write(self.queries_path, queries[-200:])

    def _update_insights(self, result: dict[str, Any], curation: dict[str, Any]) -> None:
        insights = self._read(self.insights_path)
        operations = self._read(self.insight_ops_path)
        ops: list[dict[str, Any]] = []
        for item in curation.get("insights", []):
            suggestion = item.get("suggestion") or item.get("lesson")
            if not item.get("pattern") or not suggestion:
                continue
            normalized = {
                **item,
                "suggestion": suggestion,
                "lesson": suggestion,
                "score": 2 if result.get("success") else 1,
                "retrieval_keywords": item.get("retrieval_keywords", []),
                "positive_evidence": [result["game"]] if result.get("success") else [],
                "negative_evidence": [] if result.get("success") else [result["game"]],
            }
            insights, op = evolve_one_insight(insights, normalized, bool(result.get("success")))
            if op:
                ops.append({"game": result.get("game", ""), **op})
        self._write(self.insights_path, dedupe_insights(insights))
        if ops:
            operations.extend(ops)
            self._write(self.insight_ops_path, operations[-500:])

    def _backward_used_insights(self, result: dict[str, Any]) -> None:
        """Reward or penalize insights that were retrieved for this episode.

        GMemory updates cached insights after task feedback. This lightweight
        version only touches insights that were actually exposed to the agent,
        so unrelated memory is not punished for a failed run.
        """
        used_patterns = {
            str(item.get("pattern", "")).strip().lower()
            for item in result.get("used_insights", [])
            if str(item.get("pattern", "")).strip()
        }
        if not used_patterns:
            return
        delta = 1 if result.get("success") else -2
        insights = self._read(self.insights_path)
        operations = self._read(self.insight_ops_path)
        updated: list[dict[str, Any]] = []
        ops: list[dict[str, Any]] = []
        for item in insights:
            pattern = str(item.get("pattern", "")).strip()
            if pattern.lower() not in used_patterns:
                updated.append(item)
                continue
            old_score = int(item.get("score", 1))
            new_score = old_score + delta
            op = {
                "game": result.get("game", ""),
                "operation": "BACKWARD_REWARD" if delta > 0 else "BACKWARD_PENALTY",
                "pattern": pattern,
                "old_score": old_score,
                "new_score": new_score,
                "episode_success": bool(result.get("success", False)),
            }
            if new_score <= 0:
                op["removed"] = True
            else:
                item = {**item, "score": new_score}
                updated.append(item)
            ops.append(op)
        if ops:
            self._write(self.insights_path, dedupe_insights(updated))
            operations.extend(ops)
            self._write(self.insight_ops_path, operations[-500:])

    def _ensure(self, path: Path, value: Any) -> None:
        if not path.exists():
            self._write(path, value)

    def _read(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, path: Path, value: Any) -> None:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def terms(text: str) -> set[str]:
    stop = {"the", "a", "an", "to", "in", "on", "of", "and", "you", "are", "is", "it"}
    return {t for t in re.findall(r"[a-zA-Z_]+", text.lower()) if t not in stop}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def graph_select(candidates: list[tuple[float, dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    """Select memories through seed retrieval plus one-hop expansion.

    This is a deterministic approximation of G-Memory's graph retrieval:
    high-scoring nodes become seeds, related nodes sharing keywords/evidence are
    expanded once, and the final compact set is selected from that candidate
    subgraph.
    """
    nodes = [(score, item) for score, item in candidates if score > 0]
    if not nodes:
        return []
    nodes.sort(key=lambda pair: pair[0], reverse=True)
    seeds = nodes[: min(2, len(nodes))]
    selected: dict[str, tuple[float, dict[str, Any]]] = {}
    for score, item in seeds:
        key = memory_node_key(item)
        enriched = {**item, "retrieval_reason": "seed"}
        selected[key] = (score, enriched)

    for seed_score, seed_item in seeds:
        for score, item in nodes:
            key = memory_node_key(item)
            if key in selected:
                continue
            related = memory_relatedness(seed_item, item)
            if related <= 0:
                continue
            expanded_score = score + 0.5 * seed_score * related
            expanded = {
                **item,
                "retrieval_score": round(expanded_score, 4),
                "retrieval_reason": "one-hop expansion",
                "retrieval_seed": memory_node_key(seed_item),
            }
            selected[key] = (expanded_score, expanded)

    ranked = sorted(selected.values(), key=lambda pair: pair[0], reverse=True)
    final: list[dict[str, Any]] = []
    for _, item in ranked:
        if item.get("kind") == "insight" and len([x for x in final if x.get("kind") == "insight"]) >= 2:
            continue
        final.append(item)
        if len(final) >= limit:
            break
    return final


def select_task_nodes(
    task_candidates: list[tuple[float, dict[str, Any]]],
    failure_candidates: list[tuple[float, dict[str, Any]]],
    limit: int,
) -> list[dict[str, Any]]:
    """Retrieve task/failure nodes first, matching GMemory's task-led flow."""
    task_seeds = graph_select(task_candidates, max(1, limit))
    failure_seeds = graph_select(failure_candidates, max(1, min(limit, 2)))
    selected: dict[str, dict[str, Any]] = {}
    for item in task_seeds + failure_seeds:
        selected[memory_node_key(item)] = item
    ranked = sorted(
        selected.values(),
        key=lambda item: (float(item.get("retrieval_score", 0.0)), int(item.get("final_score", 0))),
        reverse=True,
    )
    return ranked[:limit]


def retrieve_insights_for_tasks(
    insights: list[dict[str, Any]],
    task_nodes: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Attach insights by task evidence/correlation instead of direct state matching.

    This mirrors the useful part of GMemory's InsightsManager: first obtain
    related task nodes, then score rules by whether they are correlated with
    those tasks. Keyword overlap is only a tie-breaker here.
    """
    if not task_nodes or limit <= 0:
        return []
    task_games = {item.get("game", "") for item in task_nodes if item.get("game")}
    task_terms = terms(" ".join(" ".join(item.get("retrieval_terms", [])) for item in task_nodes))
    scored: list[tuple[float, dict[str, Any]]] = []
    for item in insights:
        score_weight = max(float(item.get("score", 1)), 0.0)
        if score_weight <= 0:
            continue
        positive = set(item.get("positive_evidence", []))
        negative = set(item.get("negative_evidence", []))
        evidence_hits = len(task_games & (positive | negative))
        keyword_bonus = jaccard(task_terms, terms(" ".join(item.get("retrieval_keywords", []))))
        if evidence_hits <= 0 and keyword_bonus <= 0:
            continue
        score = evidence_hits * 2.0 + keyword_bonus + min(score_weight, 5.0) * 0.05
        scored.append(
            (
                score,
                {
                    "kind": "insight",
                    "retrieval_score": round(score, 4),
                    "retrieval_reason": "task-linked insight",
                    "retrieval_seed_tasks": sorted(task_games & (positive | negative)),
                    "retrieval_terms": item.get("retrieval_keywords", []),
                    **item,
                },
            )
        )
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:limit]]


def memory_node_key(item: dict[str, Any]) -> str:
    if item.get("kind") in {"task", "failure"}:
        return f"{item.get('kind')}:{item.get('game', '')}"
    return f"{item.get('kind')}:{item.get('pattern', item.get('game', ''))}"


def memory_relatedness(left: dict[str, Any], right: dict[str, Any]) -> float:
    left_terms = terms(" ".join(left.get("retrieval_terms", [])))
    right_terms = terms(" ".join(right.get("retrieval_terms", [])))
    score = jaccard(left_terms, right_terms)
    if left.get("game") and left.get("game") == right.get("game"):
        score = max(score, 0.8)
    left_evidence = set(left.get("positive_evidence", []) + left.get("negative_evidence", []))
    right_evidence = set(right.get("positive_evidence", []) + right.get("negative_evidence", []))
    if left_evidence & right_evidence:
        score = max(score, 0.7)
    if left.get("pattern") and left.get("pattern") == right.get("pattern"):
        score = max(score, 0.6)
    return score


def reflection_text(result: dict[str, Any], failed: list[str]) -> str:
    if result["success"]:
        return "Successful episode. Reuse useful actions only when current observation and inventory match."
    if failed:
        return "Avoid repeated invalid commands: " + ", ".join(sorted(set(failed))[:8])
    return "Incomplete episode. Re-check the current objective, inspect the state, check inventory if relevant, and follow admissible commands."


def compact_text(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:limit]


def dedupe_insights(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for item in items:
        key = item.get("pattern", "unknown")
        if key not in merged:
            merged[key] = {
                **item,
                "score": int(item.get("score", 1)),
                "positive_evidence": list(item.get("positive_evidence", [])),
                "negative_evidence": list(item.get("negative_evidence", [])),
            }
        else:
            for field in ("avoid", "preconditions", "waste_patterns"):
                merged[key][field] = sorted(set(merged[key].get(field, [])) | set(item.get(field, [])))
            if item.get("suggestion") or item.get("lesson"):
                suggestion = item.get("suggestion") or item.get("lesson", "")
                merged[key]["suggestion"] = suggestion
                merged[key]["lesson"] = suggestion
            for field in ("failure_risk", "scope"):
                if item.get(field):
                    merged[key][field] = item[field]
            merged[key]["score"] = int(merged[key].get("score", 1)) + int(item.get("score", 1))
            merged[key]["positive_evidence"] = sorted(
                set(merged[key].get("positive_evidence", [])) | set(item.get("positive_evidence", []))
            )
            merged[key]["negative_evidence"] = sorted(
                set(merged[key].get("negative_evidence", [])) | set(item.get("negative_evidence", []))
            )
    return sorted(merged.values(), key=lambda item: int(item.get("score", 1)), reverse=True)


def evolve_one_insight(
    insights: list[dict[str, Any]],
    incoming: dict[str, Any],
    success: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Lightweight rule evolution: ADD / AGREE / EDIT / REMOVE."""
    pattern = (incoming.get("pattern", "") or "").strip().lower()
    if not pattern:
        return insights, None
    idx = next((i for i, x in enumerate(insights) if x.get("pattern", "").strip().lower() == pattern), -1)
    if idx < 0:
        insights.append(incoming)
        return insights, {"operation": "ADD", "pattern": incoming.get("pattern", "")}

    current = insights[idx]
    merged = {**current}
    merged["retrieval_keywords"] = sorted(
        set(current.get("retrieval_keywords", [])) | set(incoming.get("retrieval_keywords", []))
    )
    for field in ("preconditions", "avoid", "waste_patterns"):
        merged[field] = sorted(set(current.get(field, [])) | set(incoming.get(field, [])))
    merged["positive_evidence"] = sorted(
        set(current.get("positive_evidence", [])) | set(incoming.get("positive_evidence", []))
    )
    merged["negative_evidence"] = sorted(
        set(current.get("negative_evidence", [])) | set(incoming.get("negative_evidence", []))
    )

    operation = "AGREE" if success else "EDIT"
    if success:
        merged["score"] = int(current.get("score", 1)) + 1
    else:
        merged["score"] = int(current.get("score", 1)) - 1
        if incoming.get("failure_risk"):
            merged["failure_risk"] = incoming.get("failure_risk", "")
        if incoming.get("suggestion"):
            merged["suggestion"] = incoming.get("suggestion", "")
            merged["lesson"] = incoming.get("suggestion", "")

    insights[idx] = merged
    if int(merged.get("score", 0)) <= 0:
        del insights[idx]
        return insights, {"operation": "REMOVE", "pattern": current.get("pattern", "")}
    return insights, {"operation": operation, "pattern": current.get("pattern", "")}


def memory_dir_has_state(root: Path) -> bool:
    """Return True when a memory directory contains reusable experiment state."""
    if not root.exists():
        return False

    for name in STATE_FILES:
        path = root / name
        if not path.exists() or path.stat().st_size == 0:
            continue
        if path.suffix == ".json":
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return True
            if value:
                return True
        else:
            if path.read_text(encoding="utf-8").strip():
                return True
    return False
