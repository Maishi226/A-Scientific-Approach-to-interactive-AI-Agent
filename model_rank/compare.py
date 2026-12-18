"""Compare our ranking with llmfit's (not shown on the website since 2026-12-18).

    python3 compare.py [--ctx-tool PATH]

Reads output/rankings.json and ctx_tool's data/llmfit_rankings.json. Writes output/comparison.md and
output/comparison.json:
- per Mac: Spearman rank correlation between our score and llmfit's score (models both rank),
- the models whose rank differs most (Apple M4 16 GB),
- check: the 0.8B Qwen model vs gemma4:12b on every Mac where both fit.
"""
from __future__ import annotations

import argparse
import json
import statistics

import common


def ranks(values: list[float]) -> list[float]:
    """1 = highest value; ties get the average rank."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx-tool")
    a = ap.parse_args()
    ctx = common.ctx_tool_dir(a.ctx_tool)
    ours = json.loads((common.OUTPUT / "rankings.json").read_text())
    lf = json.loads((ctx / "data" / "llmfit_rankings.json").read_text())

    per_mac = {}
    for prof, rows in ours["profiles"].items():
        lmod = (lf["profiles"].get(prof) or {}).get("models") or {}
        both = [r for r in rows if (lmod.get(r["model"]) or {}).get("score") is not None]
        rho = spearman([r["score"] for r in both], [lmod[r["model"]]["score"] for r in both])
        per_mac[prof] = {"ranked_by_us": len(rows), "ranked_by_both": len(both),
                         "spearman": None if rho is None else round(rho, 3)}

    rhos = [v["spearman"] for v in per_mac.values() if v["spearman"] is not None]

    # Disagreements on the measured Mac
    prof = "apple-m4-16gb"
    rows = ours["profiles"][prof]
    lmod = lf["profiles"][prof]["models"]
    both = [r for r in rows if (lmod.get(r["model"]) or {}).get("score") is not None]
    our_rank = {r["model"]: i for i, r in enumerate(both, 1)}
    lf_sorted = sorted(both, key=lambda r: -lmod[r["model"]]["score"])
    lf_rank = {r["model"]: i for i, r in enumerate(lf_sorted, 1)}
    diff = sorted(both, key=lambda r: -abs(our_rank[r["model"]] - lf_rank[r["model"]]))[:12]

    # Check: small Qwen vs gemma4:12b
    pairs = [("qwen3.5:0.8b", "gemma4:12b"), ("qwen3.5:0.8b-mtp-q8_0", "gemma4:12b-it-q4_K_M")]
    checks = []
    for p, rws in ours["profiles"].items():
        rk = {r["model"]: r["rank"] for r in rws}
        lsc = (lf["profiles"].get(p) or {}).get("models") or {}
        for small, big in pairs:
            if small in rk and big in rk:
                ls, lb = (lsc.get(small) or {}).get("score"), (lsc.get(big) or {}).get("score")
                checks.append({"mac": p, "small": small, "big": big, "our_rank_small": rk[small],
                               "our_rank_big": rk[big], "llmfit_small": ls, "llmfit_big": lb})
    ours_ok = sum(c["our_rank_small"] > c["our_rank_big"] for c in checks)
    lf_comp = [c for c in checks if c["llmfit_small"] is not None and c["llmfit_big"] is not None]
    lf_small_first = sum(c["llmfit_small"] > c["llmfit_big"] for c in lf_comp)

    out = {"per_mac": per_mac,
           "spearman_summary": {"macs": len(rhos), "mean": round(statistics.mean(rhos), 3),
                                "min": min(rhos), "max": max(rhos)},
           "small_vs_gemma4_12b": {"cases": len(checks), "ours_small_below": ours_ok,
                                   "llmfit_cases": len(lf_comp), "llmfit_small_above": lf_small_first,
                                   "rows": checks}}
    (common.OUTPUT / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")

    L = ["# Our ranking vs llmfit's", "",
         f"Inputs: output/rankings.json ({ours['created']}), ctx_tool data/llmfit_rankings.json "
         f"({lf.get('llmfit_version')}).", "",
         "## Agreement (Spearman rank correlation, models both rank)", "",
         f"{len(rhos)} Macs: mean {out['spearman_summary']['mean']}, min {min(rhos)}, max {max(rhos)}.", "",
         "| Mac | ranked by us | ranked by both | Spearman |", "|---|---|---|---|"]
    for p, v in per_mac.items():
        L.append(f"| {p} | {v['ranked_by_us']} | {v['ranked_by_both']} | {v['spearman']} |")
    L += ["", f"## Biggest disagreements on {prof} (rank among the {len(both)} models both score)", "",
          "| model | our rank | llmfit rank | our score | quality | evidence | llmfit score |",
          "|---|---|---|---|---|---|---|"]
    for r in diff:
        L.append(f"| {r['model']} | {our_rank[r['model']]} | {lf_rank[r['model']]} | {r['score']} | "
                 f"{r['quality']} | {r['evidence']} | {lmod[r['model']]['score']} |")
    q = ours["quality"]
    for title, order in (("llmfit's top 10", lf_sorted[:10]), ("Our top 10", both[:10])):
        L += ["", f"## {title} on {prof}, with both ranks", "",
              "| model | params | our rank | llmfit rank | quality | evidence | llmfit score |",
              "|---|---|---|---|---|---|---|"]
        for r in order:
            L.append(f"| {r['model']} | {q[r['model']]['params_b']}B | {our_rank[r['model']]} | "
                     f"{lf_rank[r['model']]} | {r['quality']} | {r['evidence']} | {lmod[r['model']]['score']} |")
    un = ours.get("unranked", {}).get(prof, [])
    L += ["", f"## Not ranked on {prof}: no benchmark data ({len(un)})", "",
          ", ".join(r["model"] for r in un) or "none"]
    L += ["", "## Check: Qwen 3.5 0.8B vs Gemma 4 12B (same runner)", "",
          f"Macs where both fit: {len(checks)} pairs. Ours ranks the 0.8B model below Gemma 4 12B in "
          f"{ours_ok} of {len(checks)}. llmfit scores the 0.8B model higher in {lf_small_first} of "
          f"{len(lf_comp)} pairs it scores both.", ""]
    (common.OUTPUT / "comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:9]))
    print(L[-2])


if __name__ == "__main__":
    main()
