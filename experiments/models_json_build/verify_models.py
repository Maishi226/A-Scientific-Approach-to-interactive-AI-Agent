#!/usr/bin/env python3
"""Check the model identities in ctx_tool/data/models.json against the official sources.

Rule: Ollama decides WHICH release a model is (the file a user actually downloads);
HuggingFace gives the official facts about that release (name, publisher, parameter count).

For every model it reads, without downloading any model:
  - Ollama (registry.ollama.ai): the parameter size and family Ollama shows for this name
    (the "model_type" and "model_family" in the model's config file);
  - HuggingFace (huggingface.co/api/models/<hf_name>): whether the official name exists, its
    publisher account, and the exact parameter count (when HuggingFace knows it).

Checks:
  1. hf_name exists on HuggingFace and has not moved;
  2. HuggingFace's and Ollama's parameter counts agree within 10% (so hf_name is the release
     Ollama serves). Skipped for models with a vision part: Ollama counts only the text part.
  3. Ollama could be read (each model is tried up to 3 times);
  4. the build Ollama serves for this name on a Mac (MLX or llama.cpp) is the one in ctx.runner;
  5. the download size and the size of the weights are the ones in models.json.

Read-only: data/models.json is NOT changed. Output: verify_report.csv next to this script,
with the suggested parameter_count and provider from HuggingFace, and a summary.

Run (needs internet):
    python3 ~/Desktop/ctx_tool/experiments/models_json_build/verify_models.py
"""
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = os.path.abspath(os.path.join(HERE, "..", ".."))           # ctx_tool folder
sys.path.insert(0, CTX)

import ollama_registry as reg  # noqa: E402  (ctx_tool's own registry code, unchanged)

MODELS = os.path.join(CTX, "data", "models.json")
OUT = os.path.join(HERE, "verify_report.csv")
TRIES = 3


def billions(text):
    """'8.0B' -> 8.0, '360M' -> 0.36, '1.5T' -> 1500; None if unreadable."""
    m = re.search(r"([\d.]+)\s*([KMBT])", str(text or ""), re.I)
    if not m:
        return None
    return float(m.group(1)) * {"K": 1e-6, "M": 1e-3, "B": 1.0, "T": 1e3}[m.group(2).upper()]


def label(total):
    """Exact parameter count -> '8.03B' or '494M'."""
    if total >= 1e9:
        return f"{total / 1e9:.2f}B"
    return f"{total / 1e6:.0f}M"


def retry(function, *args):
    for attempt in range(TRIES):
        try:
            return function(*args)
        except Exception:
            if attempt == TRIES - 1:
                raise
            time.sleep(3 * (attempt + 1))


def ollama_facts(entry):
    """What Ollama's config file says for this name (the build a Mac gets)."""
    namespace, repo, tag = reg.parse_model_name(entry["ollama_name"])
    manifest, runner, variants, _ = reg.select_manifest(namespace, repo, tag, "mlx")     # what a Mac gets
    layers = manifest.get("layers", [])
    total = sum(x.get("size", 0) for x in layers) + (manifest.get("config") or {}).get("size", 0)
    kind = "image.tensor" if runner == "mlx" else "image.model"
    weights = sum(x.get("size", 0) for x in layers if str(x.get("mediaType", "")).endswith(kind))
    config = reg.read_json_blob(namespace, repo, manifest["config"]["digest"])
    return {"ollama_runner": runner, "ollama_size": config.get("model_type"),
            "ollama_family": config.get("model_family"), "ollama_file_type": config.get("file_type"),
            "ollama_total_gb": round(total / 1e9, 2), "ollama_weights_gib": round(weights / 1024 ** 3, 2)}


def hf_facts(name):
    request = urllib.request.Request(f"https://huggingface.co/api/models/{name}",
                                     headers={"User-Agent": "ctx_tool-verify"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        return {"hf_status": error.code}
    total = (data.get("safetensors") or {}).get("total")
    return {"hf_status": 200, "hf_id": data.get("id"), "hf_author": data.get("author"),
            "hf_params": total, "hf_params_b": round(total / 1e9, 3) if total else None}


def check(entry):
    hf_name = entry.get("hf_name") or entry["name"]
    row = {"ollama_name": entry["ollama_name"], "name": entry["name"], "hf_name": hf_name,
           "provider": entry.get("provider"), "family": entry.get("family"),
           "parameter_count": entry.get("parameter_count")}
    try:
        row.update(retry(ollama_facts, entry))
    except Exception as error:                     # keep going; the error is reported in the CSV
        row["ollama_error"] = str(error)[:200]
    try:
        row.update(retry(hf_facts, hf_name))
    except Exception as error:
        row["hf_error"] = str(error)[:200]

    problems = []
    if row.get("hf_status") != 200:
        problems.append(f"HuggingFace name not found ({row.get('hf_status') or row.get('hf_error')})")
    elif row.get("hf_id") and row["hf_id"] != hf_name:
        problems.append(f"HuggingFace name moved to {row['hf_id']}")
    has_vision = ((entry.get("ctx") or {}).get("projector_gib") or 0) > 0
    hf_b, ollama_b = row.get("hf_params_b"), billions(row.get("ollama_size"))
    if hf_b and ollama_b and not has_vision and abs(hf_b - ollama_b) / hf_b > 0.10:
        problems.append(f"release mismatch? HuggingFace {hf_b:g}B, Ollama {row.get('ollama_size')}")
    ctx = entry.get("ctx") or {}
    if row.get("ollama_runner") and row["ollama_runner"] != (ctx.get("runner") or "llamacpp"):
        problems.append(f"Ollama serves the {row['ollama_runner']} build, models.json says {ctx.get('runner')}")
    for key, ours, limit in (("ollama_total_gb", entry.get("download_gb"), 0.11),
                             ("ollama_weights_gib", ctx.get("weights_gib"), 0.02)):
        if row.get(key) is not None and ours is not None and abs(row[key] - ours) > limit:
            problems.append(f"size differs: {key} {row[key]}, models.json {ours}")
    if row.get("ollama_error"):
        problems.append("Ollama could not be read")

    # suggested values: official numbers from HuggingFace; Ollama's size only when HuggingFace has none
    if row.get("hf_params"):
        row["suggested_parameter_count"], row["parameter_source"] = label(row["hf_params"]), "huggingface"
    elif row.get("ollama_size"):
        row["suggested_parameter_count"], row["parameter_source"] = row["ollama_size"], "ollama"
    row["suggested_provider"] = row.get("hf_author")
    row["has_vision"] = has_vision
    row["problems"] = "; ".join(problems)
    return row


def main():
    models = json.load(open(MODELS))["models"]
    print(f"Checking {len(models)} models against Ollama and HuggingFace (read-only)...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, models))
    fields = ["ollama_name", "name", "hf_name", "provider", "family", "parameter_count",
              "ollama_runner", "ollama_size", "ollama_family", "ollama_file_type", "ollama_total_gb", "ollama_weights_gib", "has_vision",
              "hf_status", "hf_id", "hf_author", "hf_params", "hf_params_b",
              "suggested_parameter_count", "parameter_source", "suggested_provider",
              "ollama_error", "hf_error", "problems"]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if r["problems"]]
    print(f"Done. {len(rows) - len(bad)} without problems, {len(bad)} with problems.")
    for r in bad:
        print(f"  {r['ollama_name']:28s} {r['problems']}")
    print(f"Full report: {OUT}")


if __name__ == "__main__":
    main()
