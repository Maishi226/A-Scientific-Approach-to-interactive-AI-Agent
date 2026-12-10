#!/usr/bin/env python3
"""Ask llmfit, for each candidate model, what its Ollama name is.

Read-only: it only runs `llmfit info <name> --json`. It downloads no models.
Input : llmfit_candidates.txt   (next to this script)
Output: llmfit_ollama_names.json (next to this script)
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(HERE, "llmfit_candidates.txt")
OUT_FILE = os.path.join(HERE, "llmfit_ollama_names.json")

USE_NO_DASHBOARD = True


def ask(name):
    global USE_NO_DASHBOARD
    cmd = ["llmfit", "info", name, "--json"]
    if USE_NO_DASHBOARD:
        cmd.append("--no-dashboard")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return name, {"error": "timeout"}
    if p.returncode != 0 and "--no-dashboard" in cmd and "unexpected argument" in p.stderr:
        USE_NO_DASHBOARD = False
        return ask(name)
    if p.returncode != 0:
        return name, {"error": p.stderr.strip()[:200]}
    try:
        data = json.loads(p.stdout)
        m = data["models"][0]
    except Exception as e:  # noqa: BLE001
        return name, {"error": "bad output: %s" % e}
    return name, {
        "ollama_name": m.get("ollama_name"),
        "provider": m.get("provider"),
        "parameter_count": m.get("parameter_count"),
        "context_length": m.get("context_length"),
        "use_case": m.get("use_case"),
        "category": m.get("category"),
        "license": m.get("license"),
        "release_date": m.get("release_date"),
        "gguf_sources": [s.get("repo") for s in (m.get("gguf_sources") or [])],
    }


def main():
    names = [n.strip() for n in open(IN_FILE) if n.strip()]
    print("Asking llmfit about %d models. This only reads, nothing is downloaded." % len(names))
    ask(names[0])  # find out once whether --no-dashboard is accepted
    results = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(ask, n) for n in names]
        for i, f in enumerate(as_completed(futures), 1):
            name, info = f.result()
            results[name] = info
            if i % 50 == 0 or i == len(names):
                found = sum(1 for v in results.values() if v.get("ollama_name"))
                print("  %d / %d done, %d have an Ollama name" % (i, len(names), found))
    with open(OUT_FILE, "w") as fh:
        json.dump(results, fh, indent=1, ensure_ascii=False)
    found = sum(1 for v in results.values() if v.get("ollama_name"))
    errors = sum(1 for v in results.values() if v.get("error"))
    print("Done. %d with an Ollama name, %d errors." % (found, errors))
    print("Saved to", OUT_FILE)


if __name__ == "__main__":
    sys.exit(main())
