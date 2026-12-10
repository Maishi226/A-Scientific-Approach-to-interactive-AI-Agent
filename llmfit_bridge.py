"""Ask llmfit (https://github.com/AlexsJones/llmfit) to rank models for this computer.

We only use llmfit's ranking (its score, estimated speed and use case). Whether a model fits
in GPU memory is decided by ctx_tool's own algorithm (the GPU limit read from macOS, exact
download sizes and our KV formula), not by llmfit.

llmfit is optional: if it is not installed, the page still works and says how to install it.
"""
import json
import shutil
import subprocess
import threading
import time

INSTALL_HINT = "brew install AlexsJones/llmfit/llmfit"
CACHE_SECONDS = 600

# Tried in order. --force-runtime llamacpp makes llmfit rate the GGUF (llama.cpp) builds that
# Ollama downloads, instead of MLX builds; the shorter commands are fallbacks for other versions.
COMMANDS = [
    ["llmfit", "recommend", "--json", "--codes", "--no-dashboard", "--force-runtime", "llamacpp", "-n", "100000"],
    ["llmfit", "recommend", "--json", "--codes", "-n", "100000"],
    ["llmfit", "recommend", "--json", "-n", "100000"],
]

_lock = threading.Lock()
_cache = {"time": 0.0, "result": None}


def installed() -> bool:
    return shutil.which("llmfit") is not None


def _run() -> dict:
    errors = []
    for cmd in COMMANDS:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            errors.append("llmfit took too long to answer")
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
            errors.append("llmfit did not return JSON")
            continue
        try:
            version = subprocess.run(["llmfit", "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            version = ""
        ranked = {}
        for m in data.get("models", []):
            name = m.get("name")
            if name and name not in ranked:
                ranked[name] = {"score": m.get("score"), "estimated_tps": m.get("estimated_tps"),
                                "use_case": m.get("use_case"), "category": m.get("category")}
        return {"ok": True, "ranked": ranked, "version": version, "command": " ".join(cmd)}
    return {"ok": False, "ranked": {}, "error": " | ".join(e for e in errors if e) or "llmfit failed"}


def ranking() -> dict:
    """{'ok', 'ranked': {hf_name: {score, estimated_tps, use_case, category}}, 'error'?, 'installed'}.

    Cached for a few minutes, because llmfit scores its whole catalog on every call.
    """
    if not installed():
        return {"ok": False, "installed": False, "ranked": {},
                "error": f"llmfit is not installed. Install it with:  {INSTALL_HINT}"}
    with _lock:
        if _cache["result"] is not None and time.time() - _cache["time"] < CACHE_SECONDS:
            return _cache["result"]
        result = _run()
        result["installed"] = True
        if result["ok"]:
            _cache.update(time=time.time(), result=result)
        return result
