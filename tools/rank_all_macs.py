"""Rank our model list with llmfit for every Mac configuration, once, so the website does not need llmfit.

Each entry of data/models.json is scored with its own runtime (a model with both builds has two entries):
  - llama.cpp models (ctx.runner == "llamacpp"): scored by llmfit as llama.cpp
  - MLX models (ctx.runner == "mlx": Qwen3.5, Gemma 4, Qwen3.8, Qwen4): scored by llmfit as MLX

llmfit picks the runtime from the computer it runs on (macOS -> MLX, Linux -> llama.cpp), and it does not
allow --force-runtime together with --profile. So the ranking is made in two parts, on two systems:

    python3 tools/rank_all_macs.py      # on Linux: writes data/llmfit_rankings_llamacpp.json
    python3 tools/rank_all_macs.py      # on macOS: writes data/llmfit_rankings_mlx.json
    python3 tools/rank_all_macs.py --merge   # anywhere: both -> data/llmfit_rankings.json

Both parts must use the same llmfit version (--merge checks it). Each part runs, for every llmfit hardware
profile in data/mac_hardware/llmfit_profiles/ (one per Apple silicon Mac configuration, GPU-usable memory
= 74% of the memory, Apple's memory bandwidth):

    llmfit --profile <profile.json> recommend --json --codes --no-dashboard -n 100000

and keeps only its own models, checking that llmfit really used the expected runtime for each.

Only llmfit's `score` is kept, to compare with our own ranking (model_rank/compare.py); the website has not shown it
since 2026-12-18. Whether a model fits is decided by
Local Model Config Helper's own formula. (llmfit's measured / calibrated speeds change only its estimated_tps, not its
score: llmfit-core/src/analysis.rs, checked at commit bfb9fc4.) With a profile, llmfit uses the profile's
bandwidth for its speed estimate whatever the computer (resolve_gpu_bandwidth in llmfit-core/src/fit.rs).

Models missing from llmfit's built-in catalog (now: Qwen4-35B-A3B) need their data first: run `llmfit update`
(needs huggingface.co), or set LLMFIT_CUSTOM_MODELS=data/llmfit_custom_models.json (written by hand from the
model's official config.json).

Run again after a new llmfit version, a new Mac in mac_chips.json or a change to models.json, then
tools/build_site.py.
"""
import argparse
import datetime
import json
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ROOT / "data" / "mac_hardware" / "llmfit_profiles"
INDEX = ROOT / "data" / "mac_hardware" / "profiles_index.json"
MODELS = ROOT / "data" / "models.json"
OUT = ROOT / "data" / "llmfit_rankings.json"
PART = {"llamacpp": ROOT / "data" / "llmfit_rankings_llamacpp.json",
        "mlx": ROOT / "data" / "llmfit_rankings_mlx.json"}

ARGS = ["recommend", "--json", "--codes", "--no-dashboard", "-n", "100000"]


def fail(message: str) -> None:
    sys.exit(f"rank_all_macs: {message}")


def norm_runtime(text) -> str:
    return str(text or "").lower().replace(".", "").replace("-", "").replace("_", "")


def check_llmfit(llmfit: str) -> str:
    if not shutil.which(llmfit):
        fail(f"llmfit not found ({llmfit}). Install it: brew install AlexsJones/llmfit/llmfit")
    help_text = subprocess.run([llmfit, "--help"], capture_output=True, text=True, timeout=30).stdout
    version = subprocess.run([llmfit, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    if "--profile" not in help_text:
        fail(f"this llmfit ({version}) has no --profile option. Update it: brew upgrade llmfit")
    return version


def run_llmfit(llmfit: str, name: str):
    """llmfit's output for one hardware profile, or the error."""
    cmd = [llmfit, "--profile", str(PROFILES / f"{name}.json")] + ARGS
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout).strip()[:500])
        return json.loads(proc.stdout)
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        return error


def rank_part(runtime: str, llmfit: str, jobs: int = 1) -> None:
    version = check_llmfit(llmfit)
    models = json.loads(MODELS.read_text(encoding="utf-8"))["models"]
    mine = {m["name"] for m in models if ((m.get("ctx") or {}).get("runner") or "llamacpp") == runtime}
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    part = {"runtime": runtime, "llmfit_version": version, "created": datetime.date.today().isoformat(),
            "system": f"{platform.system()} {platform.machine()}",
            "command": f"{llmfit} --profile <data/mac_hardware/llmfit_profiles/NAME.json> " + " ".join(ARGS),
            "profiles": {}}
    failed, wrong_runtime = [], set()
    names = [entry["profile"] for entry in index]
    pool = ThreadPoolExecutor(max_workers=jobs)
    for i, (name, data) in enumerate(zip(names, pool.map(lambda n: run_llmfit(llmfit, n), names)), 1):
        print(f"[{i}/{len(index)}] {name} ...", flush=True)
        if isinstance(data, Exception):
            failed.append(name)
            part["profiles"][name] = {"ok": False, "error": str(data)}
            print(f"    failed: {data}")
            continue
        scores = {}
        for m in data.get("models", []):
            n = m.get("name")
            if n not in mine or n in scores:           # keep the first (best) row of each of our models
                continue
            got = norm_runtime(m.get("runtime"))
            if got != runtime:
                wrong_runtime.add(f"{n} ({m.get('runtime')})")
                continue
            scores[n] = {"score": m.get("score"), "use_case": m.get("use_case"), "runtime": m.get("runtime"),
                         "best_quant": m.get("best_quant")}
        part["profiles"][name] = {"ok": True, "scored": len(scores), "models": scores}
        print(f"    {len(scores)} of our {len(mine)} {runtime} models scored")
    PART[runtime].write_text(json.dumps(part, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {PART[runtime].relative_to(ROOT)} ({len(index) - len(failed)} of {len(index)} profiles, "
          f"{version}, {part['system']}).")
    if failed:
        print("Failed profiles: " + ", ".join(failed))
    if wrong_runtime:
        print(f"Left out because llmfit scored them with another runtime than {runtime}: "
              + ", ".join(sorted(wrong_runtime)))


def merge() -> None:
    parts = {}
    for runtime, path in PART.items():
        if not path.exists():
            fail(f"{path.relative_to(ROOT)} is missing: run this script on "
                 f"{'Linux' if runtime == 'llamacpp' else 'a Mac'} first")
        parts[runtime] = json.loads(path.read_text(encoding="utf-8"))
    versions = {p["llmfit_version"] for p in parts.values()}
    if len(versions) != 1:
        fail(f"the two parts used different llmfit versions: {sorted(versions)}. Use the same version for both.")
    entries = [(m["ollama_name"], m["name"], (m.get("ctx") or {}).get("runner") or "llamacpp")
               for m in json.loads(MODELS.read_text(encoding="utf-8"))["models"]]
    profiles = {}
    for name in parts["llamacpp"]["profiles"]:
        a, b = parts["llamacpp"]["profiles"][name], parts["mlx"]["profiles"].get(name, {"ok": False})
        ok = a.get("ok") and b.get("ok")
        profiles[name] = {"ok": bool(ok), "models": {
            ollama: part["models"][llmfit_name] for ollama, llmfit_name, runtime in entries
            for part in [a if runtime == "llamacpp" else b] if llmfit_name in part["models"]}} if ok else \
            {"ok": False, "error": a.get("error") or b.get("error")}
        if ok:
            profiles[name]["scored"] = len(profiles[name]["models"])
    result = {
        "about": "llmfit scores for the models in data/models.json, one ranking per Mac configuration, by "
                 "Ollama name. Each entry is scored with its own runtime (llama.cpp or MLX). Made by "
                 "tools/rank_all_macs.py. Only 'score' is used, to compare with our own ranking.",
        "llmfit_version": versions.pop(),
        "created": max(p["created"] for p in parts.values()),
        "parts": {r: {"system": p["system"], "created": p["created"], "command": p["command"]}
                  for r, p in parts.items()},
        "profiles": profiles,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    good = sum(1 for p in profiles.values() if p["ok"])
    print(f"Wrote {OUT.relative_to(ROOT)}: {good} of {len(profiles)} profiles. Next: python3 tools/build_site.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--merge", action="store_true", help="combine the llama.cpp and MLX parts")
    ap.add_argument("--llmfit", default="llmfit", help="path to the llmfit command")
    ap.add_argument("--jobs", type=int, default=1, help="how many llmfit runs at the same time")
    args = ap.parse_args()
    if args.merge:
        merge()
    elif platform.system() == "Darwin":
        rank_part("mlx", args.llmfit, args.jobs)
    elif platform.system() == "Linux":
        rank_part("llamacpp", args.llmfit, args.jobs)
    else:
        fail("run this on macOS (MLX part) or Linux (llama.cpp part)")
