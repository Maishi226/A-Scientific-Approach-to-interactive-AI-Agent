"""Check that the website's calculations (docs/calc.js) give the same results as the Python formulas.

    python3 tools/check_calc.py          # needs Node.js (node) on the PATH

The reference is the Python side in ctx_planner.py (fit_list, plan), fed from data/models.json and
each computer's GPU-usable memory. For every Mac configuration and every Windows graphics card (llama.cpp models
only, as on the website) it compares:
  - which models fit, in which order, and the longest context on the GPU (exact)
  - for every model that fits: capacity per KV cache type, every memory table cell, and the num_ctx
    recommendation for several task sizes (integers and texts exact, GiB figures to 1e-9)
Exits with an error if anything differs.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ctx_planner import fit_list, plan  # noqa: E402  (the Python reference)

NEEDS = [500, 4096, 6000, 16384, 32768, 50000, 131072, 300000]


JS = r"""
const Calc = require(process.argv[2]);
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};
for (const cfg of input.configs) {
  const scores = (input.rankings[cfg.profile] || {}).models || {};
  const models = cfg.windows ? input.models.filter((m) => m.ctx.runner !== "mlx") : input.models;
  const fl = Calc.fitList(models, cfg.gpu_usable_gb, scores);
  const plans = {};
  for (const f of fl.models) {
    const m = input.models.find((x) => x.ollama_name === f.ollama_name);
    plans[f.ollama_name] = input.needs.map((n) => Calc.plan(m, cfg.gpu_usable_gb, n)).concat([Calc.plan(m, cfg.gpu_usable_gb, null)]);
  }
  out[cfg.profile] = { fit: fl.models.map((f) => [f.ollama_name, f.max_ctx]), plans };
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
                scores[m["ollama_name"]] = {"score": float((mi * 37 + ci * 11) % 97)}
        out[cfg["profile"]] = {"ok": True, "models": scores}
    return out


def main():
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    configs = json.loads((ROOT / "data" / "mac_hardware" / "profiles_index.json").read_text(encoding="utf-8"))
    real = ROOT / "data" / "llmfit_rankings.json"
    rankings = json.loads(real.read_text())["profiles"] if real.exists() else fake_rankings(models, configs)
    cards = json.loads((ROOT / "data" / "windows_hardware" / "profiles_index.json").read_text(encoding="utf-8"))
    configs += [dict(c, windows=True) for c in cards]
    win = ROOT / "data" / "llmfit_rankings_windows.json"
    rankings = {**rankings, **(json.loads(win.read_text())["profiles"] if win.exists() else {})}
    payload = json.dumps({"models": models, "configs": configs, "rankings": rankings, "needs": NEEDS})
    with tempfile.TemporaryDirectory() as tmp:          # the helper script lives in the system's temp folder
        js_file = Path(tmp) / "check_calc.js"
        js_file.write_text(JS)
        proc = subprocess.run(["node", str(js_file), str(ROOT / "docs" / "calc.js")], input=payload,
                              capture_output=True, text=True, check=True)
    js = json.loads(proc.stdout)

    problems, plans_checked = [], 0
    close = lambda a, b: math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
    by_name = {m["ollama_name"]: m for m in models}
    for cfg in configs:
        p, usable = cfg["profile"], cfg["gpu_usable_gb"]
        scores = (rankings.get(p) or {}).get("models") or {}
        listed = [m for m in models if m["ctx"].get("runner") != "mlx"] if cfg.get("windows") else models
        want = [list(x) for x in fit_list(listed, usable, scores)]
        got = js[p]["fit"]
        if want != got:
            problems.append(f"{p}: fit list differs\n  python: {want[:5]}...\n  js:     {got[:5]}...")
            continue
        for name, _ in want:
            m = by_name[name]
            for need, jp in zip(NEEDS + [None], js[p]["plans"][name]):
                plans_checked += 1
                ref = plan(m, usable, need)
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
    print(f"checked {len(configs) - len(cards)} Mac configurations and {len(cards)} graphics cards, {plans_checked} memory plans; ordering tested with {source}")
    if problems:
        print(f"{len(problems)} DIFFERENCES:")
        print("\n".join(problems[:30]))
        sys.exit(1)
    print("OK: the website's calculations match the Python formulas exactly")


if __name__ == "__main__":
    main()
