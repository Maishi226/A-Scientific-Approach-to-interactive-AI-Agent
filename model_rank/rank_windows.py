"""Our model ranking for every graphics card in ../data/windows_hardware/ (Windows PCs).

    python3 rank_windows.py          (run in ctx_tool/model_rank, after rank.py)

Writes output/rankings_windows.json. Same rules as rank.py: score = quality x speed factor, only models that fit
fully on the GPU, models without benchmark evidence are listed under "unranked". Differences:
  - only llama.cpp models: on Windows, Ollama uses llama.cpp by default, not MLX;
  - GPU-usable memory = 74% of the card's memory, NOT tested on any graphics card (see gpu_cards.json);
  - the speed estimate uses the llama.cpp efficiency calibrated on an Apple M4, NOT tested on graphics cards.
    Published llama.cpp results for Radeon RX 7000 and 9000 cards (Llama 2 7B Q4_0, collected by whichllm) work out
    at about 0.56 to 0.79, around our 0.677, so AMD uses the same value.
The quality scores are taken from output/rankings.json, so whichllm and its index are not needed here.
"""
from __future__ import annotations

import datetime
import json
import sys

import common
from speed import read_bytes, speed_factor, tok_per_s


def build() -> dict:
    ctx = common.ctx_tool_dir(None)
    sys.path.insert(0, str(ctx))
    import ctx_planner

    base = json.loads((common.OUTPUT / "rankings.json").read_text(encoding="utf-8"))
    sha = common.sha256(ctx / "data" / "models.json")
    if base["inputs"]["ctx_tool_models_json_sha256"] != sha:
        sys.exit("data/models.json changed since output/rankings.json was made: run rank.py first")
    quality, efficiency = base["quality"], base["speed"]["efficiency"]
    models = [m for m in common.load_models(ctx) if (m["ctx"].get("runner") or "llamacpp") == "llamacpp"]
    by_name = {m["ollama_name"]: m for m in models}
    index_file = ctx / "data" / "windows_hardware" / "profiles_index.json"
    profiles, unranked = {}, {}
    for cfg in json.loads(index_file.read_text(encoding="utf-8")):
        rows, skipped = [], []
        for name, max_ctx in ctx_planner.fit_list(models, cfg["gpu_usable_gb"], {}):
            q = quality[name]
            rb = read_bytes(by_name[name], q["active_params_b"], q["params_b"])
            tps = tok_per_s(rb, "llamacpp", cfg["bandwidth_gbps"], efficiency)
            row = {"model": name, "est_tok_per_s": None if tps is None else round(tps, 1),
                   "longest_context_on_gpu": max_ctx}
            if q["evidence"] == "none":
                skipped.append({**row, "reason": "no benchmark data"})
                continue
            sf = speed_factor(tps)
            rows.append({"score": round(q["quality"] * sf, 1), "quality": q["quality"], "evidence": q["evidence"],
                         "speed_factor": round(sf, 3), **row})
        rows.sort(key=lambda r: (-r["score"], -r["quality"], r["model"]))
        for i, r in enumerate(rows, 1):
            r["rank"] = i
        profiles[cfg["profile"]] = rows
        unranked[cfg["profile"]] = sorted(skipped, key=lambda r: r["model"])
    return {"about": "Our own model ranking for Windows graphics cards (model_rank/rank_windows.py).",
            "created": datetime.date.today().isoformat(),
            "not_tested": "GPU-usable memory (74%) and speed were measured only on an Apple M4 with 16GB, not on any "
                          "graphics card.",
            "inputs": {"ctx_tool_models_json_sha256": sha,
                       "windows_profiles_index_sha256": common.sha256(index_file),
                       "quality_from": f"output/rankings.json, created {base['created']}"},
            "speed": {"floor_tok_per_s": base["speed"]["floor_tok_per_s"], "efficiency_llamacpp": efficiency["llamacpp"]},
            "profiles": profiles, "unranked": unranked}


if __name__ == "__main__":
    out = build()
    path = common.OUTPUT / "rankings_windows.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path.name}: {len(out['profiles'])} cards, {sum(map(len, out['profiles'].values()))} ranked rows, "
          f"{sum(map(len, out['unranked'].values()))} unranked rows")
