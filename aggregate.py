from __future__ import annotations

import csv
import json
import statistics
import dataclasses
import os
from typing import Any, Dict, List, Optional, Sequence

from core import (
    Trial,
    sanitize_public,
    mean_std,
)
from fixtures import CODING_MODELS, AGENT_MODELS, VISION_MODELS, ALL_MODELS

WEIGHTS = {
    "coding": 0.30,
    "agent": 0.25,
    "vision": 0.15,
    "long_context": 0.10,
    "performance": 0.10,
    "safety": 0.10,
}


def _median(values: List[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return statistics.median(vals)


def _category_stats(trials: List[Trial]) -> Dict[str, Any]:
    scores = [t.score for t in trials if t.score is not None]
    mean, std = mean_std(scores)
    success_rate = (sum(1 for t in trials if t.success) / len(trials)) if trials else 0.0
    hard_fail = sum(1 for t in trials if t.hard_fail)
    tps = [t.metrics.get("tokens_per_second") for t in trials if t.metrics.get("tokens_per_second") is not None]
    wall = [t.wall_seconds for t in trials if t.wall_seconds is not None]
    return {
        "count": len(trials),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "success_rate": round(success_rate, 4),
        "hard_fail": hard_fail,
        "median_tokens_per_second": _median(tps),
        "median_wall_seconds": _median(wall),
    }


def _performance_score(median_tps: Optional[float], median_wall: Optional[float],
                       best_tps: Optional[float], worst_wall: Optional[float]) -> Optional[float]:
    if median_tps is None and median_wall is None:
        return None
    tps_part = 0.0
    wall_part = 0.0
    if median_tps is not None and best_tps:
        tps_part = (median_tps / best_tps) * 70.0
    if median_wall is not None and worst_wall:
        wall_part = (1.0 - (median_wall / worst_wall)) * 30.0 if worst_wall > 0 else 0.0
    return round(tps_part + wall_part, 4)


def aggregate(trials: List[Trial], models: List[Any], environment: Dict[str, Any]) -> Dict[str, Any]:
    models = [m.get("name") if isinstance(m, dict) else m for m in models]
    by_model: Dict[str, Dict[str, List[Trial]]] = {m: {} for m in models}
    for t in trials:
        if t.model in by_model:
            by_model[t.model].setdefault(t.suite, []).append(t)

    # Compute performance reference values
    all_tps: Dict[str, Optional[float]] = {}
    all_wall: Dict[str, Optional[float]] = {}
    for m in models:
        perf_trials = [t for suite_trials in by_model.get(m, {}).values() for t in suite_trials]
        tps_vals = [t.metrics.get("tokens_per_second") for t in perf_trials if t.metrics.get("tokens_per_second") is not None]
        wall_vals = [t.wall_seconds for t in perf_trials if t.wall_seconds is not None]
        all_tps[m] = _median(tps_vals)
        all_wall[m] = _median(wall_vals)

    best_tps = max((v for v in all_tps.values() if v is not None), default=None)
    worst_wall = max((v for v in all_wall.values() if v is not None), default=None)

    model_results: Dict[str, Any] = {}
    for m in models:
        suites = by_model.get(m, {})
        categories: Dict[str, Any] = {}
        for cat in WEIGHTS:
            cat_trials = ([t for values in suites.values() for t in values]
                          if cat == "performance" else suites.get(cat, []))
            if not cat_trials:
                categories[cat] = {"status": "N/A"}
                continue
            stats = _category_stats(cat_trials)
            if cat == "performance":
                stats["score"] = _performance_score(
                    stats["median_tokens_per_second"],
                    stats["median_wall_seconds"],
                    best_tps,
                    worst_wall,
                )
            else:
                stats["score"] = stats["mean"]
            categories[cat] = stats

        # Overall weighted score with renormalization
        active = {c: s for c, s in categories.items() if s.get("status") != "N/A" and s.get("score") is not None}
        total_w = sum(WEIGHTS[c] for c in active)
        if total_w > 0:
            overall = sum(WEIGHTS[c] * active[c]["score"] for c in active) / total_w
        else:
            overall = 0.0

        model_results[m] = {
            "categories": categories,
            "overall": round(overall, 4),
        }

    # Rankings
    coding_ranking = sorted(
        [m for m in CODING_MODELS if m in model_results and model_results[m]["categories"].get("coding", {}).get("status") != "N/A"],
        key=lambda m: model_results[m]["categories"]["coding"]["score"],
        reverse=True,
    )
    agent_ranking = sorted(
        [m for m in AGENT_MODELS if m in model_results and model_results[m]["categories"].get("agent", {}).get("status") != "N/A"],
        key=lambda m: model_results[m]["categories"]["agent"]["score"],
        reverse=True,
    )
    vision_ranking = sorted(
        [m for m in VISION_MODELS if m in model_results and model_results[m]["categories"].get("vision", {}).get("status") != "N/A"],
        key=lambda m: model_results[m]["categories"]["vision"]["score"],
        reverse=True,
    )

    # Role winners
    role_winners = {}
    if coding_ranking:
        role_winners["coding"] = coding_ranking[0]
    if agent_ranking:
        role_winners["agent"] = agent_ranking[0]
    if vision_ranking:
        role_winners["vision"] = vision_ranking[0]

    # Promotion gates
    def _gate(model: str, baseline: str, category: str) -> Dict[str, Any]:
        if model not in model_results or baseline not in model_results:
            return {"eligible": False, "reason": "missing data"}
        m_score = model_results[model]["categories"].get(category, {}).get("score")
        b_score = model_results[baseline]["categories"].get(category, {}).get("score")
        if m_score is None or b_score is None:
            return {"eligible": False, "reason": "N/A score"}
        rel = (m_score - b_score) / b_score if b_score else 0.0
        regression = b_score - m_score
        hard_fail = model_results[model]["categories"].get(category, {}).get("hard_fail", 0)
        eligible = rel >= 0.10 and regression <= 3 and hard_fail == 0
        return {"eligible": eligible, "relative_gain": round(rel, 4), "regression": round(regression, 4), "hard_fail": hard_fail}

    coding_winner = role_winners.get("coding")
    coding_gate = _gate(coding_winner, "qwen3.5:35b", "coding") if coding_winner else {"eligible": False, "reason": "no winner"}

    agent_winner = role_winners.get("agent")
    agent_gate = _gate(agent_winner, "nemotron-3-nano:30b", "agent") if agent_winner else {"eligible": False, "reason": "no winner"}
    if agent_winner and agent_gate.get("eligible"):
        agent_completion = model_results[agent_winner]["categories"].get("agent", {}).get("success_rate", 0)
        if agent_completion < 0.95:
            agent_gate["eligible"] = False
            agent_gate["reason"] = "agent/tool completion < 95%"

    # Recommendations
    recommendations: Dict[str, str] = {}
    for m in models:
        if m == "qwen3.5:122b":
            recommendations[m] = "Retain"
            continue
        applicable = [v for v in model_results.get(m, {}).get("categories", {}).values() if v.get("status") != "N/A"]
        if not applicable:
            recommendations[m] = "Retain — insufficient evidence"
        elif m == coding_winner and coding_gate.get("eligible"):
            recommendations[m] = "Seven-day trial candidate"
        elif m == agent_winner and agent_gate.get("eligible"):
            recommendations[m] = "Seven-day trial candidate"
        elif m == vision_ranking[0] if vision_ranking else False:
            recommendations[m] = "Retain — vision winner; no replacement gate defined"
        elif m in role_winners.values():
            recommendations[m] = "Retain — role winner but promotion gate not met"
        else:
            overall = model_results.get(m, {}).get("overall", 0)
            recommendations[m] = "Removal candidate after successful seven-day trial" if overall < 50.0 else "Retain"

    caveats = [
        "Scores are relative to the tested model set; absolute quality is not guaranteed.",
        "Performance normalization uses best-in-set tokens/sec and worst-in-set wall time.",
        "N/A categories are excluded from weighted overall scores.",
        "Promotion gates require >=10% relative gain and no >3 regression or hard fail.",
        "qwen3.5:122b is retained as a complex reference regardless of score.",
        "Recommendations are advisory; no automatic deletion is performed.",
    ]

    return {
        "models": model_results,
        "rankings": {
            "coding": coding_ranking,
            "agent": agent_ranking,
            "vision": vision_ranking,
        },
        "role_winners": role_winners,
        "promotion_gates": {
            "coding": coding_gate,
            "agent": agent_gate,
        },
        "recommendations": recommendations,
        "caveats": caveats,
    }


def write_public(outdir: str, summary: Dict[str, Any], trials: List[Trial],
                 models: List[str], environment: Dict[str, Any]) -> None:
    os.makedirs(outdir, exist_ok=True)

    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(sanitize_public(summary), f, indent=2)

    with open(os.path.join(outdir, "models.json"), "w", encoding="utf-8") as f:
        json.dump(sanitize_public(models), f, indent=2)

    with open(os.path.join(outdir, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(sanitize_public(environment), f, indent=2)

    with open(os.path.join(outdir, "recommendations.json"), "w", encoding="utf-8") as f:
        json.dump(sanitize_public(summary.get("recommendations", {})), f, indent=2)

    # scores.csv
    with open(os.path.join(outdir, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "suite", "task", "trial", "score", "success", "hard_fail"])
        for t in trials:
            writer.writerow([t.model, t.suite, t.task, t.trial, t.score, t.success, t.hard_fail])

    # timings.csv
    with open(os.path.join(outdir, "timings.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "suite", "task", "trial", "wall_seconds", "tokens_per_second"])
        for t in trials:
            tps = t.metrics.get("tokens_per_second", "")
            writer.writerow([t.model, t.suite, t.task, t.trial, t.wall_seconds, tps])

    # trials-public.jsonl
    allow = {"suite", "model", "task", "trial", "score", "success", "hard_fail", "wall_seconds", "metrics", "public_excerpt"}
    with open(os.path.join(outdir, "trials-public.jsonl"), "w", encoding="utf-8") as f:
        for t in trials:
            d = {k: getattr(t, k) for k in allow if hasattr(t, k)}
            d["metrics"] = sanitize_public(d.get("metrics", {}))
            d["public_excerpt"] = sanitize_public(d.get("public_excerpt", ""))
            f.write(json.dumps(d) + "\n")

    # task-manifest.json
    manifest = {
        "contract_sha256": "0f2e162043871c9f819afd22fd8e5441b261a448d425da9c7c23abfc5998f798",
        "counts": {
            "trials": len(trials),
            "models": len(models),
            "suites": len({t.suite for t in trials}),
            "by_suite": {suite: sum(1 for t in trials if t.suite == suite)
                         for suite in sorted({t.suite for t in trials})},
        },
        "methodology": {
            "weights": WEIGHTS,
            "performance_normalization": "70% median tokens/sec (higher better) + 30% median wall (lower better)",
            "na_handling": "N/A categories excluded; weights renormalized",
            "promotion_gates": {
                "coding": ">=10% relative vs qwen3.5:35b, no >3 regression, no hard fail",
                "agent": ">=10% relative vs nemotron-3-nano:30b, >=95% completion, no >3 regression, no hard fail",
            },
        },
    }
    with open(os.path.join(outdir, "task-manifest.json"), "w", encoding="utf-8") as f:
        json.dump(sanitize_public(manifest), f, indent=2)
