"""Ask whichllm (https://github.com/Andyyyy64/whichllm) to rank models for this computer.

whichllm ranks models by real benchmark results (Artificial Analysis, LiveBench, Chatbot Arena,
Open LLM Leaderboard), newer generations first. It names models by their HuggingFace repo, often
a GGUF repo such as 'unsloth/gemma-4-12b-it-GGUF', so we match each result to our curated list
(data/models.json) by the model's base name. Results that are not in our list are ignored.

Like llmfit, whichllm only ranks: whether a model fits is decided by ctx_tool's own algorithm.
whichllm is optional.
"""
import json
import re
import shutil
import subprocess
import threading
import time

import catalog

INSTALL_HINT = "pip install whichllm   (or: brew install andyyyy64/whichllm/whichllm)"
CACHE_SECONDS = 600
COMMANDS = [
    ["whichllm", "--json", "--top", "1000"],
    ["whichllm", "--json"],
]

_lock = threading.Lock()
_cache = {"time": 0.0, "result": None}


def installed() -> bool:
    return shutil.which("whichllm") is not None


def _key(repo: str) -> str:
    """'unsloth/gemma-4-12b-it-GGUF' -> 'gemma-4-12b-it'; 'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF' -> 'llama-3.1-8b-instruct'."""
    name = repo.split("/")[-1].lower()
    name = re.sub(r"-gguf$", "", name)
    return re.sub(r"^meta-", "", name)


def _catalog_keys() -> dict:
    keys = {}
    for m in catalog.models():
        keys.setdefault(_key(m["name"]), m)
        for repo in m.get("gguf_sources") or []:
            keys.setdefault(_key(repo), m)
    return keys


def _run() -> dict:
    errors = []
    for cmd in COMMANDS:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            errors.append("whichllm took too long to answer")
            continue
        except OSError as error:
            errors.append(str(error))
            continue
        if proc.returncode != 0:
            errors.append((proc.stderr or proc.stdout).strip()[:300])
            continue
        try:
            data = json.loads(proc.stdout)
        except ValueError:
            errors.append("whichllm did not return JSON")
            continue
        try:
            version = subprocess.run(["whichllm", "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            version = ""
        keys = _catalog_keys()
        ranked = {}                                   # catalog name -> whichllm result (best rank wins)
        for m in data.get("models", []):
            entry = keys.get(_key(m.get("model_id") or "")) or keys.get(_key(m.get("artifact_repo_id") or ""))
            if not entry or entry["name"] in ranked:
                continue
            ranked[entry["name"]] = {"score": m.get("quality_score"), "rank": m.get("rank"),
                                     "estimated_tps": m.get("estimated_tok_per_sec"),
                                     "matched": m.get("artifact_repo_id") or m.get("model_id"),
                                     "evidence": m.get("benchmark_source")}
        return {"ok": True, "ranked": ranked, "version": version, "total": len(data.get("models", []))}
    return {"ok": False, "ranked": {}, "error": " | ".join(e for e in errors if e) or "whichllm failed"}


def ranking() -> dict:
    """{'ok', 'installed', 'ranked': {catalog name: {score, rank, ...}}, 'error'?}. Cached for a few minutes."""
    if not installed():
        return {"ok": False, "installed": False, "ranked": {},
                "error": f"whichllm is not installed. Install it with:  {INSTALL_HINT}"}
    with _lock:
        if _cache["result"] is not None and time.time() - _cache["time"] < CACHE_SECONDS:
            return _cache["result"]
        result = _run()
        result["installed"] = True
        if result["ok"]:
            _cache.update(time=time.time(), result=result)
        return result
