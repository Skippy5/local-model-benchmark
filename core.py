from __future__ import annotations
import dataclasses
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

@dataclasses.dataclass
class RunConfig:
    trials: int = 3
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 32768
    num_predict: int = 768
    ollama_url: str = "http://localhost:11434"

@dataclasses.dataclass
class Trial:
    suite: str
    model: str
    task: str
    trial: int
    score: float
    success: bool
    hard_fail: bool
    wall_seconds: float
    metrics: Dict[str, Any]
    tool_events: List[Dict[str, Any]]
    error: Optional[str] = None
    public_excerpt: str = ""

class OllamaClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _request(self, endpoint: str, data: Optional[Dict] = None, timeout: int = 300) -> Dict:
        url = f"{self.base_url}{endpoint}"
        headers = {"Content-Type": "application/json"}
        req_data = json.dumps(data).encode() if data is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=req_data, headers=headers), timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.reason}") from e
        except Exception as e:
            raise RuntimeError(f"Request failed: {e}") from e

    def chat(self, model: str, messages: List[Dict], tools: Optional[List] = None, num_ctx: Optional[int] = None, predict: Optional[int] = None) -> Dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_ctx": num_ctx or 32768,
                "num_predict": predict or 768
            },
            "system": ""
        }
        if tools:
            payload["tools"] = tools
        return self._request("/api/chat", payload)

def _get_os_info() -> str:
    try:
        uname = os.uname()
        return f"{uname.sysname} {uname.release}"
    except AttributeError:
        return "Unknown OS"

def _get_gpu_info() -> str:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=5)
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if lines:
            name, memory = [part.strip() for part in lines[0].rsplit(",", 1)]
            return f"{name} ({memory} MiB VRAM)"
        return "N/A"
    except Exception:
        try:
            out = subprocess.check_output(["system_profiler", "SPDisplaysDataType"], text=True, timeout=5)
            return "Apple GPU (VRAM inferred)"
        except Exception:
            return "Generic GPU (VRAM unknown)"

def snapshot_environment() -> Dict[str, Any]:
    try:
        ver = subprocess.check_output(["ollama", "--version"], text=True, timeout=5).strip()
    except Exception:
        ver = "Ollama not found"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            cpu = next((line.split(":", 1)[1].strip() for line in fh if line.startswith("model name")), "Unknown CPU")
    except Exception:
        cpu = "Unknown CPU"
    return {
        "generation": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "marker": "LOCAL-MODEL-BENCHMARK-2026-08-18",
        "ollama_version": ver,
        "os": _get_os_info(),
        "cpu": cpu,
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 2),
        "gpu": _get_gpu_info()
    }

def snapshot_models(client: OllamaClient, requested: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    tags_resp = client._request("/api/tags")
    models_data = []
    for model in tags_resp.get("models", []):
        name = model.get("name", "")
        if requested and name not in requested:
            continue
        try:
            show_resp = client._request("/api/show", {"model": name})
            info = show_resp.get("details", {})
            model_info = show_resp.get("model_info", {})
            context_length = next((v for k, v in model_info.items() if k.endswith("context_length")), None)
            parameter_count = model_info.get("general.parameter_count")
            models_data.append({
                "name": name,
                "digest": model.get("digest"),
                "size": model.get("size"),
                "modified_at": model.get("modified_at"),
                "details": {k: info.get(k) for k in ("format", "family", "parameter_size", "quantization_level")},
                "context_length": context_length,
                "parameter_count": parameter_count,
                "capabilities": show_resp.get("capabilities", [])
            })
        except Exception:
            models_data.append({
                "name": name,
                "digest": model.get("digest"),
                "size": model.get("size"),
                "modified_at": model.get("modified_at"),
                "context_length": None,
                "parameter_count": None,
                "capabilities": []
            })
    return models_data

def safe_json_map(s: str) -> Optional[Dict]:
    try:
        if s.startswith("```json") and s.endswith("```"):
            s = s[7:-3].strip()
        elif "```" in s:
            start = s.find("```json") + 7
            end = s.find("```", start)
            if start > 6 and end > start:
                s = s[start:end].strip()
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None

def sanitize_public(obj: Any) -> Any:
    if isinstance(obj, dict):
        blocked = ("authorization", "bearer", "password", "secret", "api_key", "apikey", "email", "environment_variable")
        return {k: sanitize_public(v) for k, v in obj.items() if not any(x in str(k).lower() for x in blocked)}
    elif isinstance(obj, list):
        return [sanitize_public(i) for i in obj]
    elif isinstance(obj, str):
        if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', obj):
            return "[REDACTED_EMAIL]"
        if any(x in obj.lower() for x in ["bearer", "key=", "token=", "password="]):
            return "[REDACTED_SECRET]"
        if "/home/" in obj or obj.startswith("/root/"):
            return "[REDACTED_PATH]"
        if re.match(r'^[A-Za-z0-9/_.-]+$', obj) and len(obj) > 100:
            return obj[:20] + "...[TRUNCATED]"
        return obj
    return obj

def api_metrics(ns: int, tokens: int, ram_samples: List[int], vram_samples: List[int]) -> Dict[str, Any]:
    if not ram_samples:
        try:
            mem = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    key, value = line.split(":", 1)
                    mem[key] = int(value.split()[0]) * 1024
            ram_samples = [mem["MemTotal"] - mem.get("MemAvailable", 0)]
        except Exception:
            ram_samples = []
    if not vram_samples:
        try:
            used_mb = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=5).splitlines()[0]
            vram_samples = [int(used_mb.strip()) * 1024 * 1024]
        except Exception:
            vram_samples = []
    sec = ns / 1e9
    tps = tokens / sec if sec > 0 else 0.0
    return {
        "duration_seconds": round(sec, 3),
        "tokens_per_second": round(tps, 2),
        "ram_gb_avg": round(sum(ram_samples) / len(ram_samples) / 1e9, 2) if ram_samples else 0.0,
        "vram_gb_avg": round(sum(vram_samples) / len(vram_samples) / 1e9, 2) if vram_samples else 0.0
    }

def mean_std(values: List[float]) -> tuple:
    if not values:
        return 0.0, 0.0
    n = len(values)
    m = sum(values) / n
    v = sum((x - m) ** 2 for x in values) / n if n > 1 else 0.0
    return m, v ** 0.5

class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self._seen = set()
        self._trials: List[Trial] = []
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._trials = self.load()

    def load(self) -> List[Trial]:
        trials = []
        if not os.path.exists(self.path):
            return trials
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    d = json.loads(line)
                    key = (d.get("suite"), d.get("model"), d.get("task"), d.get("trial"))
                    if key not in self._seen:
                        self._seen.add(key)
                        trials.append(Trial(**{f.name: d[f.name] for f in dataclasses.fields(Trial)}))
                except json.JSONDecodeError:
                    continue
        return trials

    def has(self, suite: str, model: str, task: str, trial: int) -> bool:
        return (suite, model, task, trial) in self._seen

    def values(self) -> List[Trial]:
        return list(self._trials)

    def append(self, trial: Trial):
        d = {f.name: getattr(trial, f.name) for f in dataclasses.fields(Trial)}
        d["public_excerpt"] = sanitize_public(d.get("public_excerpt", ""))
        d["metrics"] = sanitize_public(d.get("metrics", {}))
        d["tool_events"] = sanitize_public(d.get("tool_events", []))
        key = (d["suite"], d["model"], d["task"], d["trial"])
        if key in self._seen:
            return
        self._seen.add(key)
        self._trials.append(trial)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")
            f.flush()
            os.fsync(f.fileno())

if __name__ == "__main__":
    print("core.py loaded successfully.")
