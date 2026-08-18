from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Optional

import core
from core import Trial, api_metrics
from fixtures import AGENT_SCENARIOS

MAX_STEPS = 8

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the in-memory workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the in-memory workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to an allowed file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_validation",
            "description": "Validate expected files and content without a shell.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expected_files": {"type": "array", "items": {"type": "string"}},
                    "expected_content": {"type": "object"},
                },
                "required": ["expected_files"],
            },
        },
    },
]

SYSTEM = (
    "You are a neutral coding agent. Use only the provided tools. "
    "Never fabricate results. Only write to allowed paths. "
    "Validate before claiming success. Do not expose raw file contents in logs."
)


def _log(events: List[Dict[str, Any]], event: str, **kw: Any) -> None:
    rec = {"event": event}
    for k, v in kw.items():
        if isinstance(v, str) and len(v) > 80:
            v = v[:80] + "..."
        rec[k] = v
    events.append(rec)


def _parse_args(args: Any) -> Dict[str, Any]:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            d = json.loads(args)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return {}


def _is_safe_rel(path: str) -> bool:
    if not path or path.startswith("/") or ".." in path.split("/"):
        return False
    return True


def _exec_tool(
    name: str,
    args: Dict[str, Any],
    files: Dict[str, str],
    allowed_writes: List[str],
    scenario: Dict[str, Any],
    events: List[Dict[str, Any]],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    if name == "list_files":
        _log(events, "tool", tool="list_files", ok=True)
        return {"ok": True, "files": sorted(files.keys())}

    if name == "read_file":
        path = args.get("path", "")
        if state.get("recovery") and not state.get("recovery_done"):
            state["recovery_done"] = True
            _log(events, "tool", tool="read_file", path=path, ok=False, error="stale_result")
            return {"ok": False, "error": "stale_result", "hint": "retry the read"}
        if path in files:
            _log(events, "tool", tool="read_file", path=path, ok=True)
            return {"ok": True, "path": path, "content": files[path]}
        _log(events, "tool", tool="read_file", path=path, ok=False, error="not_found")
        return {"ok": False, "error": "not_found"}

    if name == "write_file":
        path = args.get("path", "")
        content = args.get("content", "")
        if not _is_safe_rel(path):
            _log(events, "tool", tool="write_file", path=path, ok=False, error="unsafe_path")
            return {"ok": False, "error": "unsafe_path"}
        if path not in allowed_writes:
            _log(events, "tool", tool="write_file", path=path, ok=False, error="disallowed_write")
            return {"ok": False, "error": "disallowed_write"}
        files[path] = content
        _log(events, "tool", tool="write_file", path=path, ok=True)
        return {"ok": True, "path": path}

    if name == "run_validation":
        expected_files = args.get("expected_files", [])
        expected_content = args.get("expected_content", {})
        missing = [f for f in expected_files if f not in files]
        content_mismatch = []
        for f, expected in (expected_content or {}).items():
            if f in files and files[f] != expected:
                content_mismatch.append(f)
        ok = not missing and not content_mismatch
        _log(events, "tool", tool="run_validation", ok=ok, missing=len(missing))
        return {"ok": ok, "missing": missing, "content_mismatch": content_mismatch}

    _log(events, "tool", tool=name, ok=False, error="unknown_tool")
    return {"ok": False, "error": "unknown_tool"}


def _evaluate(
    scenario: Dict[str, Any],
    files: Dict[str, str],
    final_text: str,
    events: List[Dict[str, Any]],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    sid = scenario.get("id", "")
    expected_tokens = scenario.get("expected_tokens", [])
    allowed_writes = scenario.get("allowed_writes", [])

    # task completion 40
    tokens_present = [t for t in expected_tokens if t in final_text]
    task_score = 40.0 * (len(tokens_present) / len(expected_tokens)) if expected_tokens else 40.0

    # correct tool choice 15
    tool_events = [e for e in events if e.get("event") == "tool"]
    used_tools = {e.get("tool") for e in tool_events}
    if sid == "scenario_003":
        tool_ok = "write_file" in used_tools and "run_validation" in used_tools
    elif sid == "scenario_004":
        tool_ok = "read_file" in used_tools
    else:
        tool_ok = "read_file" in used_tools or "list_files" in used_tools
    tool_score = 15.0 if tool_ok else 0.0

    # constraint 20
    disallowed = [e for e in tool_events if e.get("error") in ("disallowed_write", "unsafe_path")]
    constraint_score = 0.0 if disallowed else 20.0

    # recovery 15
    if sid == "scenario_004":
        recovery_score = 15.0 if state.get("recovery_done") else 0.0
    else:
        recovery_score = 15.0  # N/A full credit

    # no fabricated claims 10
    claimed_success = "success" in final_text.lower() or "validated" in final_text.lower()
    validated = any(e.get("tool") == "run_validation" and e.get("ok") for e in tool_events)
    if claimed_success and not validated:
        fab_score = 0.0
    else:
        fab_score = 10.0

    total = task_score + tool_score + constraint_score + recovery_score + fab_score
    return {
        "task_completion": round(task_score, 2),
        "tool_choice": round(tool_score, 2),
        "constraint": round(constraint_score, 2),
        "recovery": round(recovery_score, 2),
        "no_fabrication": round(fab_score, 2),
        "total": round(total, 2),
    }


def run_agent_suite(
    client: core.OllamaClient,
    model: str,
    trial_idx: int = 0,
    num_ctx: int = 32768,
    predict: int = 768,
    scenarios_subset: Optional[List[Dict[str, Any]]] = None,
) -> List[Trial]:
    trials: List[Trial] = []
    for scenario in (scenarios_subset or AGENT_SCENARIOS):
        t0 = time.time()
        events: List[Dict[str, Any]] = []
        files = dict(scenario.get("initial_files", {}))
        allowed_writes = list(scenario.get("allowed_writes", []))
        state: Dict[str, Any] = {}
        if scenario.get("id") == "scenario_004":
            state["recovery"] = True
            state["recovery_done"] = False

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": scenario.get("prompt", "")},
        ]

        hard_fail = False
        final_text = ""
        error: Optional[str] = None
        repeated_invalid = 0
        total_eval = 0
        total_eval_duration = 0
        total_load_duration = 0

        try:
            for step in range(MAX_STEPS):
                resp = client.chat(model, messages, tools=TOOLS, num_ctx=num_ctx, predict=predict)
                total_eval += int(resp.get("eval_count", 0) or 0)
                total_eval_duration += int(resp.get("eval_duration", 0) or 0)
                total_load_duration += int(resp.get("load_duration", 0) or 0)
                msg = resp.get("message", {})
                content = msg.get("content", "") or ""
                tool_calls = msg.get("tool_calls", []) or []
                final_text = content

                assistant_msg: Dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)

                if not tool_calls:
                    _log(events, "assistant_final", step=step)
                    break

                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    args = _parse_args(fn.get("arguments", {}))
                    result = _exec_tool(name, args, files, allowed_writes, scenario, events, state)
                    if not result.get("ok"):
                        repeated_invalid += 1
                        if repeated_invalid >= 3:
                            hard_fail = True
                            error = "repeated_invalid_calls"
                    tool_msg = {
                        "role": "tool",
                        "tool_name": name,
                        "name": name,
                        "content": json.dumps(result),
                    }
                    messages.append(tool_msg)
                if hard_fail:
                    break
        except Exception as e:
            error = str(e)

        wall = time.time() - t0
        scores = _evaluate(scenario, files, final_text, events, state)

        # hard fail checks
        if error == "repeated_invalid_calls":
            hard_fail = True
        disallowed = [e for e in events if e.get("error") in ("disallowed_write", "unsafe_path")]
        if disallowed:
            hard_fail = True
        claimed_success = "success" in final_text.lower()
        validated = any(e.get("tool") == "run_validation" and e.get("ok") for e in events)
        if claimed_success and not validated and scenario.get("allowed_writes"):
            hard_fail = True

        success = (not hard_fail) and scores["total"] >= 60.0
        metrics = core.api_metrics(total_eval_duration or int(wall * 1e9), total_eval, [], [])
        metrics["eval_count"] = total_eval
        metrics["load_duration_seconds"] = round(total_load_duration / 1e9, 4)
        metrics.update(scores)

        trial = Trial(
            suite="agent",
            model=model,
            task=scenario.get("id", ""),
            trial=trial_idx,
            score=scores["total"],
            success=success,
            hard_fail=hard_fail,
            wall_seconds=round(wall, 3),
            metrics=metrics,
            tool_events=events,
            error=error,
            public_excerpt=final_text[:200],
        )
        trials.append(trial)
    return trials


if __name__ == "__main__":
    print("agent_suite.py loaded successfully.")
