"""Rank our llama.cpp models with llmfit for every Windows graphics card, the counterpart of rank_all_macs.py.

    LLMFIT_CUSTOM_MODELS=data/llmfit_custom_models.json python3 tools/rank_all_windows.py --jobs 4     # on Linux

Writes data/llmfit_rankings_windows.json, by Ollama name. Must run on Linux: llmfit picks the runtime from the
computer it runs on, and on Windows Ollama uses llama.cpp by default. The profiles (data/windows_hardware/
llmfit_profiles/) give llmfit 74% of the card's memory, which is NOT tested on any graphics card. Uses the same
llmfit command and checks as rank_all_macs.py. LLMFIT_CUSTOM_MODELS adds Qwen4, which llmfit 1.1.22 does not know.
"""
import argparse
import datetime
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_all_macs as base  # noqa: E402

HARDWARE = base.ROOT / "data" / "windows_hardware"
OUT = base.ROOT / "data" / "llmfit_rankings_windows.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llmfit", default="llmfit")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if platform.system() != "Linux":
        base.fail("run this on Linux (llmfit must score for llama.cpp)")
    version = base.check_llmfit(args.llmfit)
    base.PROFILES = HARDWARE / "llmfit_profiles"
    models = json.loads(base.MODELS.read_text(encoding="utf-8"))["models"]
    ours = [(m["ollama_name"], m["name"]) for m in models if (m["ctx"].get("runner") or "llamacpp") == "llamacpp"]
    wanted = {name for _, name in ours}
    names = [e["profile"] for e in json.loads((HARDWARE / "profiles_index.json").read_text(encoding="utf-8"))]
    profiles = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name, data in zip(names, pool.map(lambda n: base.run_llmfit(args.llmfit, n), names)):
            if isinstance(data, Exception):
                base.fail(f"{name}: {data}")
            found = {}
            for m in data.get("models", []):
                if m.get("name") in wanted and m["name"] not in found:
                    if base.norm_runtime(m.get("runtime")) != "llamacpp":
                        base.fail(f"{name}: {m['name']} was scored with {m.get('runtime')}")
                    found[m["name"]] = {k: m.get(k) for k in ("score", "use_case", "runtime", "best_quant")}
            entry = {ollama: found[n] for ollama, n in ours if n in found}
            profiles[name] = {"ok": True, "scored": len(entry), "models": entry}
    never = sorted(o for o, _ in ours if not any(o in p["models"] for p in profiles.values()))
    result = {"about": "llmfit scores for the llama.cpp models in data/models.json, one ranking per Windows graphics "
                       "card. Made by tools/rank_all_windows.py.",
              "not_tested": "GPU-usable memory = 74% of the card's memory, measured only on an Apple M4 with 16GB.",
              "llmfit_version": version, "created": datetime.date.today().isoformat(),
              "system": f"{platform.system()} {platform.machine()}", "profiles": profiles}
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(base.ROOT)}: {len(profiles)} cards, {version}; never scored: {never}")


if __name__ == "__main__":
    main()
