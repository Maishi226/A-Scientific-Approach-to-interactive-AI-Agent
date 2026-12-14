"""Check that the website's calculations (docs/calc.js) give the same results as the Python formulas.

    python3 tools/check_calc.py          # needs Node.js (node) on the PATH

The Python side below (py_fit_list, py_plan) is the reference: ctx_planner.py's formulas, fed from
data/models.json and each Mac configuration's GPU-usable memory (it is the same logic as the earlier
local version of Local Model Config Helper, removed on 2026-12-14). For every Mac configuration (58) it compares:
  - which models fit, in which order, and the longest context on the GPU (exact)
  - for every model that fits: capacity per KV cache type, every memory table cell, and the num_ctx
    recommendation for several task sizes (integers and texts exact, GiB figures to 1e-9)
Exits with an error if anything differs.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ctx_planner import GB, KV_TYPES, KVLayout, describe_layout, kv_bytes, max_tokens, round_down, round_up  # noqa: E402

HEADROOM, OVERHEAD, MIN_USEFUL_CTX = 0.9, 0.5, 4096
TABLE_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072]
NEEDS = [500, 4096, 6000, 16384, 32768, 50000, 131072, 300000]


def fmt_k(tokens):
    return f"{tokens / 1024:.1f}K".replace(".0K", "K")


def layout_of(m):
    c = m.get("ctx") or {}
    kv = c.get("kv_layout")
    if not kv:
        return None
    return KVLayout(full=kv["full"], swa=kv["swa"], window=kv["window"], n_full=kv["n_full"], n_swa=kv["n_swa"],
                    n_fixed=kv["n_fixed"], native=c.get("native_context") or kv.get("native") or 0,
                    note=kv.get("note") or "")


def py_fit_list(models, usable, scores):
    bpe = dict(KV_TYPES)["f16"]
    fits = []
    for m in models:
        c = m.get("ctx") or {}
        layout = layout_of(m)
        if layout is None or c.get("weights_gib") is None:
            continue
        model_gb = c["weights_gib"] + (c.get("projector_gib") or 0.0)
        native = c.get("native_context") or layout.native or None
        if (c.get("runner") or "llamacpp") == "mlx":
            if usable - model_gb - OVERHEAD <= 0:
                continue
            max_ctx = None
        else:
            budget = (usable - model_gb - OVERHEAD) * HEADROOM * GB
            max_ctx = round_down(max_tokens(layout, budget, bpe, native)) if budget > 0 else 0
            if max_ctx < MIN_USEFUL_CTX:
                continue
        score = (scores.get(m["name"]) or {}).get("score")
        fits.append({"name": m["name"], "max_ctx": max_ctx, "score": score, "download_gb": m.get("download_gb")})
    fits.sort(key=lambda x: (x["score"] is None, -(x["score"] or 0), -(x["download_gb"] or 0)))
    return [(f["name"], f["max_ctx"]) for f in fits]


def py_plan(m, usable, need):
    c = m["ctx"]
    layout = layout_of(m)
    if (c.get("runner") or "llamacpp") == "mlx":
        if need is None:
            return {"mlx": True}
        num_ctx = round_up(need)
        if layout.native and num_ctx > layout.native:
            return {"mlx": True, "fits": False, "message": f"The task needs about {fmt_k(num_ctx)} tokens, but this "
                    f"model supports at most {layout.native:,}. Shorten the input (split it, summarise it, or "
                    "retrieve only the relevant parts)."}
        return {"mlx": True, "fits": True,
                "message": f"Ollama's MLX engine takes your whole {need:,}-token request (input + output). There is nothing to set."}
    model_gb = c["weights_gib"] + (c.get("projector_gib") or 0.0)
    kv_budget = (usable - model_gb - OVERHEAD) * HEADROOM * GB
    bpe = dict(KV_TYPES)
    names = [k for k, _ in KV_TYPES]
    capacity = {k: round_down(max_tokens(layout, kv_budget, bpe[k])) if kv_budget > 0 else 0 for k in names}
    table = []
    for t in TABLE_LENGTHS:
        for k in names:
            kv_gb = kv_bytes(layout, t, bpe[k]) / GB
            table.append((t, k, kv_gb, model_gb + OVERHEAD + kv_gb, kv_budget > 0 and t <= capacity[k],
                          bool(layout.native and t > layout.native)))
    out = {"capacity": capacity, "table": table, "lines": describe_layout(layout, bpe["f16"], "f16")}
    if need is not None:
        num_ctx = round_up(need)
        if layout.native and num_ctx > layout.native:
            out["rec"] = (False, None, None)
        else:
            kv = next((k for k in names if capacity[k] >= num_ctx), None)
            out["rec"] = (False, None, None) if kv is None else \
                (True, num_ctx, kv, model_gb + OVERHEAD + kv_bytes(layout, num_ctx, bpe[kv]) / GB)
    return out


JS = r"""
const Calc = require(process.argv[2]);
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};
for (const cfg of input.configs) {
  const scores = (input.rankings[cfg.profile] || {}).models || {};
  const fl = Calc.fitList(input.models, cfg.gpu_usable_gb, scores);
  const plans = {};
  for (const f of fl.models) {
    const m = input.models.find((x) => x.name === f.name);
    plans[f.name] = input.needs.map((n) => Calc.plan(m, cfg.gpu_usable_gb, n)).concat([Calc.plan(m, cfg.gpu_usable_gb, null)]);
  }
  out[cfg.profile] = { fit: fl.models.map((f) => [f.name, f.max_ctx]), plans };
}
process.stdout.write(JSON.stringify(out));
"""


def fake_rankings(models, configs):
    """Deterministic made-up scores, so the ordering rule is tested even before real rankings exist."""
    out = {}
    for ci, cfg in enumerate(configs):
        scores = {}
        for mi, m in enumerate(models):
            if (mi + ci) % 3:                       # leave some unscored
                scores[m["name"]] = {"score": float((mi * 37 + ci * 11) % 97)}
        out[cfg["profile"]] = {"ok": True, "models": scores}
    return out


def main():
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    configs = json.loads((ROOT / "data" / "mac_hardware" / "profiles_index.json").read_text(encoding="utf-8"))
    real = ROOT / "data" / "llmfit_rankings.json"
    rankings = json.loads(real.read_text())["profiles"] if real.exists() else fake_rankings(models, configs)
    payload = json.dumps({"models": models, "configs": configs, "rankings": rankings, "needs": NEEDS})
    js_file = ROOT / "tools" / ".check_calc.js"
    js_file.write_text(JS)
    try:
        proc = subprocess.run(["node", str(js_file), str(ROOT / "docs" / "calc.js")], input=payload,
                              capture_output=True, text=True, check=True)
    finally:
        js_file.unlink()
    js = json.loads(proc.stdout)

    problems, plans_checked = [], 0
    close = lambda a, b: math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
    by_name = {m["name"]: m for m in models}
    for cfg in configs:
        p, usable = cfg["profile"], cfg["gpu_usable_gb"]
        scores = (rankings.get(p) or {}).get("models") or {}
        want = [list(x) for x in py_fit_list(models, usable, scores)]
        got = js[p]["fit"]
        if want != got:
            problems.append(f"{p}: fit list differs\n  python: {want[:5]}...\n  js:     {got[:5]}...")
            continue
        for name, _ in want:
            m = by_name[name]
            for need, jp in zip(NEEDS + [None], js[p]["plans"][name]):
                plans_checked += 1
                ref = py_plan(m, usable, need)
                where = f"{p} / {m['ollama_name']} / need={need}"
                if ref.get("mlx"):
                    if jp["runner"] != "mlx":
                        problems.append(f"{where}: runner")
                    r = jp["recommendation"]
                    if need is not None and (r["fits"] != ref["fits"] or r["message"] != ref["message"]):
                        problems.append(f"{where}: MLX recommendation\n  {ref}\n  {r}")
                    continue
                if jp["capacity"] != ref["capacity"]:
                    problems.append(f"{where}: capacity {ref['capacity']} vs {jp['capacity']}")
                if jp["layout_lines"] != ref["lines"]:
                    problems.append(f"{where}: layout text\n  {ref['lines']}\n  {jp['layout_lines']}")
                cells = [(row["tokens"], k, cell["kv_gb"], cell["total_gb"], cell["fits"], row["beyond_native"])
                         for row in jp["table"] for k, cell in row["cells"].items()]
                for a, b in zip(ref["table"], cells):
                    if a[0] != b[0] or a[1] != b[1] or a[4] != b[4] or a[5] != b[5] or not close(a[2], b[2]) \
                            or not close(a[3], b[3]):
                        problems.append(f"{where}: table cell {a} vs {b}")
                if need is not None:
                    r = jp["recommendation"]
                    want_rec = ref["rec"]
                    if r["fits"] != want_rec[0] or (want_rec[0] and (r["num_ctx"] != want_rec[1]
                                                                     or r["kv_type"] != want_rec[2]
                                                                     or not close(r["total_gb"], want_rec[3]))):
                        problems.append(f"{where}: recommendation {want_rec} vs {r}")
    source = "real llmfit rankings" if real.exists() else "made-up scores (no data/llmfit_rankings.json yet)"
    print(f"checked {len(configs)} Mac configurations, {plans_checked} memory plans; ordering tested with {source}")
    if problems:
        print(f"{len(problems)} DIFFERENCES:")
        print("\n".join(problems[:30]))
        sys.exit(1)
    print("OK: the website's calculations match the Python formulas exactly")


if __name__ == "__main__":
    main()
