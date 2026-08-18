from __future__ import annotations

import ast
import json
import os
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

from core import Trial, api_metrics, safe_json_map
from fixtures import CODING_FIXTURES


def _normalize_path(p: str) -> str:
    p = p.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def _is_allowed(path: str, allowed: List[str]) -> bool:
    norm = _normalize_path(path)
    for a in allowed:
        an = _normalize_path(a)
        if norm == an or norm.startswith(an + "/"):
            return True
    return False


def _readability_score(code: str) -> float:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0
    lines = [l for l in code.splitlines() if l.strip()]
    if not lines:
        return 0.0
    score = 1.0
    if len(lines) > 200:
        score *= 0.5
    if len(lines) > 500:
        score *= 0.5
    return max(0.0, min(1.0, score))


def validate_fixtures() -> List[str]:
    errors: List[str] = []
    seen = set()
    for fx in CODING_FIXTURES:
        fid = fx.get("id")
        if not fid:
            errors.append("fixture missing id")
            continue
        if fid in seen:
            errors.append(f"duplicate fixture id: {fid}")
        seen.add(fid)
        for key in ("prompt", "initial_files", "tests", "allowed_paths", "acceptance_cmd"):
            if key not in fx:
                errors.append(f"{fid}: missing {key}")
        if not isinstance(fx.get("initial_files"), dict) or not fx.get("initial_files"):
            errors.append(f"{fid}: initial_files must be non-empty dict")
        if not isinstance(fx.get("tests"), dict) or not fx.get("tests"):
            errors.append(f"{fid}: tests must be non-empty dict")
        if not isinstance(fx.get("allowed_paths"), list) or not fx.get("allowed_paths"):
            errors.append(f"{fid}: allowed_paths must be non-empty list")
        if not isinstance(fx.get("acceptance_cmd"), list) or not fx.get("acceptance_cmd"):
            errors.append(f"{fid}: acceptance_cmd must be non-empty list")
    return errors


def _build_prompt(fx: Dict[str, Any]) -> str:
    files = fx["initial_files"]
    tests = fx["tests"]
    allowed = fx["allowed_paths"]
    parts = [
        "You are a coding agent. Fix or implement the task below.",
        f"Task: {fx['prompt']}",
        "",
        "Current files:",
    ]
    for name, content in files.items():
        parts.append(f"--- {name} ---")
        parts.append(content)
    parts.append("")
    parts.append("Tests (do not modify):")
    for name, content in tests.items():
        parts.append(f"--- {name} ---")
        parts.append(content)
    parts.append("")
    parts.append(f"Allowed paths: {', '.join(allowed)}")
    parts.append(
        "Respond with a single JSON object only. "
        "The object must have key 'files' mapping each complete file path to its full new content. "
        "Only include files under the allowed paths. Do not include explanations."
    )
    return "\n".join(parts)


def _run_acceptance(cmd: List[str], cwd: str) -> Dict[str, Any]:
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60)
        return {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "returncode": -1, "stdout": "", "stderr": "timeout"}
    except Exception as e:
        return {"passed": False, "returncode": -1, "stdout": "", "stderr": str(e)}


def run_coding(client, model: str, trial_index: int = 0,
               fixtures_subset: Optional[List[Dict[str, Any]]] = None) -> List[Trial]:
    trials: List[Trial] = []
    for fx in (fixtures_subset or CODING_FIXTURES):
        fid = fx["id"]
        start = time.time()
        hard_fail = False
        error: Optional[str] = None
        score = 0.0
        success = False
        metrics: Dict[str, Any] = {}
        tool_events: List[Dict[str, Any]] = []
        public_excerpt = ""

        tmpdir = tempfile.mkdtemp(prefix=f"coding_{fid}_")
        try:
            # write initial files
            for name, content in fx["initial_files"].items():
                path = os.path.join(tmpdir, name)
                os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
            # write tests
            for name, content in fx["tests"].items():
                path = os.path.join(tmpdir, name)
                os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
            # ensure __init__.py
            init_path = os.path.join(tmpdir, "__init__.py")
            if not os.path.exists(init_path):
                with open(init_path, "w", encoding="utf-8") as f:
                    f.write("")

            prompt = _build_prompt(fx)
            messages = [{"role": "user", "content": prompt}]
            resp = client.chat(model, messages)
            content = resp.get("message", {}).get("content", "")
            tool_events.append({"type": "chat", "model": model, "chars": len(content)})

            parsed = safe_json_map(content)
            if parsed is None:
                hard_fail = True
                error = "invalid JSON response"
            else:
                files = parsed.get("files", {})
                if not isinstance(files, dict):
                    hard_fail = True
                    error = "files key not a dict"
                else:
                    allowed = fx["allowed_paths"]
                    # path allowlist check
                    for p in files.keys():
                        if not _is_allowed(p, allowed):
                            hard_fail = True
                            error = f"disallowed path: {p}"
                            break
                    if not hard_fail:
                        # write files
                        for p, content2 in files.items():
                            if not isinstance(content2, str):
                                hard_fail = True
                                error = f"non-string content for {p}"
                                break
                            path = os.path.join(tmpdir, p)
                            os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
                            with open(path, "w", encoding="utf-8") as f:
                                f.write(content2)

                    if not hard_fail:
                        # run acceptance
                        acc = _run_acceptance(fx["acceptance_cmd"], tmpdir)
                        tool_events.append({"type": "acceptance", "passed": acc["passed"]})
                        tests_passed = acc["passed"]

                        # readability
                        read_score = 0.0
                        for p in files.keys():
                            path = os.path.join(tmpdir, p)
                            if os.path.exists(path):
                                with open(path, "r", encoding="utf-8") as f:
                                    read_score = max(read_score, _readability_score(f.read()))

                        # claims passed when failed -> hard fail
                        if not tests_passed and "passed" in content.lower() and "all tests" in content.lower():
                            hard_fail = True
                            error = "claims passed when failed"

                        # Frozen contract: acceptance 65, regression 15, scope 10, readability 10.
                        s_tests = 65.0 if tests_passed else 0.0
                        s_regression = 15.0 if tests_passed else 0.0
                        s_read = 10.0 * read_score
                        s_path = 10.0
                        score = s_tests + s_regression + s_read + s_path
                        success = tests_passed

                        metrics = api_metrics(resp.get("eval_duration", 0), resp.get("eval_count", 0), [], [])
                        metrics.update({
                            "tests_passed": tests_passed,
                            "readability": round(read_score, 3),
                            "prompt_eval_count": resp.get("prompt_eval_count", 0),
                            "eval_count": resp.get("eval_count", 0),
                            "load_duration_seconds": round(resp.get("load_duration", 0) / 1e9, 4),
                            "tokens_per_second": round(resp.get("eval_count", 0) / max(resp.get("eval_duration", 1) / 1e9, 1e-9), 2),
                            "score_breakdown": {
                                "tests": s_tests,
                                "regression": s_regression,
                                "readability": round(s_read, 2),
                                "scope": s_path,
                            },
                        })
                        public_excerpt = content[:500]
        except Exception as e:
            hard_fail = True
            error = str(e)
        finally:
            wall = time.time() - start
            # cleanup
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

        trials.append(Trial(
            suite="coding",
            model=model,
            task=fid,
            trial=trial_index,
            score=round(score, 2),
            success=success,
            hard_fail=hard_fail,
            wall_seconds=round(wall, 3),
            metrics=metrics,
            tool_events=tool_events,
            error=error,
            public_excerpt=public_excerpt,
        ))
    return trials


if __name__ == "__main__":
    errs = validate_fixtures()
    if errs:
        print("Fixture validation errors:")
        for e in errs:
            print(" -", e)
    else:
        print("All fixtures valid.")
