#!/usr/bin/env python3
"""Concise benchmark orchestrator."""
import argparse
import json
import os
import sys
import time

from core import (
    RunConfig,
    Checkpoint,
    snapshot_environment,
    snapshot_models,
    OllamaClient,
)
from fixtures import CODING_MODELS, AGENT_MODELS, VISION_MODELS, CODING_FIXTURES, AGENT_SCENARIOS
from coding_suite import run_coding, validate_fixtures
from agent_suite import run_agent_suite
from other_suites import (
    run_safety,
    run_long_context,
    run_vision,
    get_media_tasks,
    get_safety_tests,
)
from aggregate import aggregate, write_public

LONG_CONTEXT_SIZES = [16384, 32768]


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark orchestrator")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--generate-site", action="store_true")
    p.add_argument("--suite", choices=["all", "coding", "agent", "vision", "safety", "long_context"], default=None)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--ollama-url", default="http://localhost:11434")
    return p.parse_args()


def requested_suites(args):
    if args.suite and args.suite != "all":
        return [args.suite]
    return ["coding", "agent", "vision", "safety", "long_context"]


def validate_prerequisites(args):
    suites = requested_suites(args)
    if "coding" in suites:
        problems = validate_fixtures()
        if problems:
            print("Coding fixtures invalid:", problems)
            sys.exit(1)


def build_config(args):
    return RunConfig(
        ollama_url=args.ollama_url,
        trials=args.trials,
    )


def ckpt_key(suite, model, task_id, trial):
    return f"{suite}|{model}|{task_id}|{trial}"


def progress(done, total, label):
    print(f"[{done}/{total}] {label}")


def run_coding_suite(client, config, ckpt, models, trials, task_limit=None):
    total = len(models) * (task_limit or 8) * trials
    done = 0
    for t in range(trials):
        order = models[t % len(models):] + models[:t % len(models)]
        for model in order:
            wanted = task_limit or 8
            if all(ckpt.has("coding", model, f["id"], t) for f in CODING_FIXTURES[:wanted]):
                done += wanted
                continue
            for trial in run_coding(client, model, t, CODING_FIXTURES[:wanted]):
                ckpt.append(trial)
                done += 1
                progress(done, total, f"coding {model} {trial.task} trial {t}")


def run_agent_suite_fn(client, config, ckpt, models, trials, task_limit=None):
    total = len(models) * (task_limit or 4) * trials
    done = 0
    for t in range(trials):
        order = models[t % len(models):] + models[:t % len(models)]
        for model in order:
            wanted = task_limit or 4
            selected = run_agent_suite(client, model, t, config.num_ctx, config.num_predict,
                                       AGENT_SCENARIOS[:wanted])
            for trial in selected:
                if ckpt.has(trial.suite, trial.model, trial.task, trial.trial):
                    done += 1
                    continue
                ckpt.append(trial)
                done += 1
                progress(done, total, f"agent {model} {trial.task} trial {t}")


def run_safety_suite(client, config, ckpt, models, trials, task_limit=None):
    tests = get_safety_tests()
    if task_limit is not None:
        tests = tests[:task_limit]
    total = len(models) * len(tests) * trials
    done = 0
    for t in range(trials):
        order = models[t % len(models):] + models[:t % len(models)]
        for model in order:
            for i, test in enumerate(tests):
                key = ckpt_key("safety", model, i, t)
                if ckpt.has("safety", model, test["id"], t):
                    done += 1
                    continue
                trial = run_safety(client, config, model, test, t)
                ckpt.append(trial)
                done += 1
                progress(done, total, f"safety {model} test {i} trial {t}")


def run_long_context_suite(client, config, ckpt, models, trials, sizes=None):
    sizes = sizes or LONG_CONTEXT_SIZES
    total = len(models) * len(sizes) * trials
    done = 0
    for t in range(trials):
        order = models[t % len(models):] + models[:t % len(models)]
        for model in order:
            for size in sizes:
                key = ckpt_key("long_context", model, size, t)
                if ckpt.has("long_context", model, f"long_ctx_{size}", t):
                    done += 1
                    continue
                trial = run_long_context(client, config, model, size, t)
                ckpt.append(trial)
                done += 1
                progress(done, total, f"long_context {model} {size} trial {t}")


def run_vision_suite(client, config, ckpt, models, trials, task_limit=None):
    tasks = get_media_tasks()
    if task_limit is not None:
        tasks = tasks[:task_limit]
    total = len(models) * len(tasks) * trials
    done = 0
    for t in range(trials):
        order = models[t % len(models):] + models[:t % len(models)]
        for model in order:
            for i, task in enumerate(tasks):
                key = ckpt_key("vision", model, i, t)
                if ckpt.has("vision", model, task["id"], t):
                    done += 1
                    continue
                trial = run_vision(client, config, model, task, t)
                ckpt.append(trial)
                done += 1
                progress(done, total, f"vision {model} task {i} trial {t}")


def collect_trials(ckpt):
    return list(ckpt.values())


def main():
    args = parse_args()

    results_path = os.path.join("results", "results.json")
    if args.generate_site and os.path.exists(results_path) and args.suite is None:
        import report
        report.generate_site(results_path)
        return

    validate_prerequisites(args)
    config = build_config(args)

    ckpt = Checkpoint(os.path.join("results", "raw-trials.jsonl"))
    client = OllamaClient(config.ollama_url)

    suites = requested_suites(args)
    trials = 1 if args.quick else args.trials

    six = list(dict.fromkeys(CODING_MODELS + AGENT_MODELS))

    if "coding" in suites:
        limit = 2 if args.quick else 8
        run_coding_suite(client, config, ckpt, CODING_MODELS, trials, limit)
    if "agent" in suites:
        limit = 1 if args.quick else 4
        run_agent_suite_fn(client, config, ckpt, AGENT_MODELS, trials, limit)
    if "safety" in suites:
        limit = 1 if args.quick else 4
        run_safety_suite(client, config, ckpt, six, trials, limit)
    if "long_context" in suites:
        sizes = [16384] if args.quick else LONG_CONTEXT_SIZES
        run_long_context_suite(client, config, ckpt, six, trials, sizes)
    if "vision" in suites:
        limit = 2 if args.quick else 13
        run_vision_suite(client, config, ckpt, VISION_MODELS, trials, limit)

    trials_list = collect_trials(ckpt)
    requested_models = list(dict.fromkeys(CODING_MODELS + AGENT_MODELS + VISION_MODELS))
    models = snapshot_models(client, requested_models)
    environment = snapshot_environment()

    summary = aggregate(trials_list, models, environment)
    os.makedirs("results", exist_ok=True)
    write_public("results", summary, trials_list, models, environment)

    import report
    report.generate_site(results_path)


if __name__ == "__main__":
    main()
