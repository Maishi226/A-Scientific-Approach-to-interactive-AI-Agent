"""Build our model ranking for every Mac configuration.

    python3 rank.py [--ctx-tool PATH]       (run in ctx_tool/model_rank)

Writes output/rankings.json. Our score = quality (quality.py) x speed factor (speed.py).
Only models that fit fully on the GPU of that Mac are ranked, using ctx_tool's own fit rule
(ctx_planner.fit_list: GPU-usable memory 74%, KV cache for at least 4K tokens for llama.cpp models).
Models with no benchmark evidence at all (not even a base model) are not ranked (option C): they are
listed per Mac under "unranked" with the reason "no benchmark data".
"""
from __future__ import annotations

import argparse
import hashlib
import datetime
import json
import sys

import common
from quality import QualityModel
from speed import SPEED_FLOOR, calibration, read_bytes, speed_factor, tok_per_s


def build(ctx_arg: str | None = None) -> dict:
    ctx = common.ctx_tool_dir(ctx_arg)
    sys.path.insert(0, str(ctx))
    import ctx_planner  # ctx_tool's fit rule, unchanged

    models = common.load_models(ctx)
    by_name = {m["ollama_name"]: m for m in models}
    macs = common.load_macs(ctx)
    manual = json.loads(common.MOE_ACTIVE.read_text())["models"]

    qm = QualityModel()
    quality = {}
    for m in models:
        q = qm.score(m)
        act, act_src = qm.active_params_b(m, manual)
        q["active_params_b"] = None if act is None else round(act, 3)
        q["active_source"] = act_src
        q["runner"] = (m.get("ctx") or {}).get("runner") or "llamacpp"
        q["hf_name"] = m.get("hf_name") or m["name"]
        q["ranked"] = q["evidence"] != "none"
        quality[m["ollama_name"]] = q

    cal = calibration(by_name)
    profiles, unranked = {}, {}
    for cfg in macs:
        rows, skipped = [], []
        for name, max_ctx in ctx_planner.fit_list(models, cfg["gpu_usable_gb"], {}):
            m, q = by_name[name], quality[name]
            rb = read_bytes(m, q["active_params_b"], q["params_b"])
            tps = tok_per_s(rb, q["runner"], cfg.get("bandwidth_gbps"), cal["efficiency"])
            sf = speed_factor(tps)
            if q["evidence"] == "none":
                skipped.append({"model": name, "reason": "no benchmark data",
                                "est_tok_per_s": None if tps is None else round(tps, 1),
                                "longest_context_on_gpu": max_ctx})
                continue
            rows.append({"model": name, "score": round(q["quality"] * sf, 1), "quality": q["quality"],
                         "evidence": q["evidence"], "est_tok_per_s": None if tps is None else round(tps, 1),
                         "speed_factor": round(sf, 3), "longest_context_on_gpu": max_ctx})
        rows.sort(key=lambda r: (-r["score"], -r["quality"], r["model"]))
        for i, r in enumerate(rows, 1):
            r["rank"] = i
        profiles[cfg["profile"]] = rows
        unranked[cfg["profile"]] = sorted(skipped, key=lambda r: r["model"])

    return {
        "about": "Our own model ranking (model_rank). score = quality x speed factor; see README.md.",
        "created": datetime.date.today().isoformat(),
        "inputs": {
            "ctx_tool_models_json_sha256": common.sha256(ctx / "data" / "models.json"),
            "ctx_tool_macs_json_sha256": common.sha256(ctx / "docs" / "data" / "macs.json"),
            "whichllm_version_code": common.WHICHLLM_VERSION,
            "whichllm_installed": qm.whichllm_installed,
            "whichllm_index_built_at": qm.index_built_at,
            "whichllm_index_file": common.WHICHLLM_INDEX.name,
            "whichllm_index_sha256": hashlib.sha256(common.WHICHLLM_INDEX.read_bytes()).hexdigest(),
            "whichllm_index_sources": qm.index_sources,
        },
        "speed": {"floor_tok_per_s": SPEED_FLOOR, **cal},
        "quality": quality,
        "profiles": profiles,
        "unranked": unranked,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx-tool", help="ctx_tool folder (default ~/Desktop/ctx_tool)")
    ap.add_argument("--out", default=str(common.OUTPUT / "rankings.json"))
    a = ap.parse_args()
    out = build(a.ctx_tool)
    common.OUTPUT.mkdir(exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    n = sum(len(v) for v in out["profiles"].values())
    ev = {}
    for q in out["quality"].values():
        ev[q["evidence"]] = ev.get(q["evidence"], 0) + 1
    u = sum(len(v) for v in out["unranked"].values())
    print(f"wrote {a.out}: {len(out['quality'])} models, {len(out['profiles'])} Macs, {n} ranked rows, "
          f"{u} unranked rows (no benchmark data)")
    print("evidence:", ev)
    print("speed efficiency:", out["speed"]["efficiency"], "spread:", out["speed"]["spread"])


if __name__ == "__main__":
    main()
