"""Copy the data the website needs into docs/data/ (the website is served from docs/ by GitHub Pages).

    python3 tools/build_site.py

Writes:
  docs/data/models.json           copy of data/models.json
  docs/data/macs.json             every Mac configuration (from data/mac_hardware/), with sources
  docs/data/llmfit_rankings.json  copy of data/llmfit_rankings.json (made by tools/rank_all_macs.py), if present
  docs/data/our_rankings.json     our own ranking per Mac, from model_rank/output/rankings.json, if present
  docs/data/windows.json          every graphics card (NVIDIA and AMD, from data/windows_hardware/), in the same format as macs.json
  docs/data/llmfit_rankings_windows.json, our_rankings_windows.json   the two rankings per card (only what the site shows)

Edit the files in data/, never the copies in docs/data/. Run this after every change to data/.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "docs" / "data"


def macs() -> dict:
    chips = json.loads((DATA / "mac_hardware" / "mac_chips.json").read_text(encoding="utf-8"))
    index = json.loads((DATA / "mac_hardware" / "profiles_index.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in chips["chips"]}
    return {
        "checked": chips["checked"],
        "gpu_usable": chips["gpu_usable"],
        "chips": [{"id": c["id"], "chip": c["chip"], "bins": c["bins"],
                   "bandwidth_official": c["bandwidth_official"],
                   "bandwidth_as_written": c["bandwidth_as_written"],
                   "bandwidth_source": c["bandwidth_sources"][0],
                   "memory_source": c["memory_sources"][0]["url"],
                   "notes": c.get("notes")} for c in chips["chips"]],
        "configs": [dict(e, chip_notes=by_id[e["chip_id"]].get("notes")) for e in index],
    }


def windows() -> dict:
    """The graphics cards for Windows PCs, in the format of macs()."""
    cards = json.loads((DATA / "windows_hardware" / "gpu_cards.json").read_text(encoding="utf-8"))
    index = json.loads((DATA / "windows_hardware" / "profiles_index.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in cards["chips"]}
    usable = cards["gpu_usable"]
    return {
        "checked": cards["checked"],
        "gpu_usable": {"fraction": usable["fraction"], "measured": None, "measured_elsewhere": usable["measured_elsewhere"]},
        "chips": [{"id": c["id"], "brand": c["brand"], "chip": c["chip"], "form": c["form"], "bins": c["bins"],
                   "bandwidth_official": c["bandwidth_official"],
                   "bandwidth_as_written": c["bandwidth_as_written"],
                   "bandwidth_source": c["bandwidth_sources"][0],
                   "memory_source": c["memory_sources"][0]["url"],
                   "notes": c.get("notes"),
                   **({"ollama_windows": c["ollama_windows"]} if "ollama_windows" in c else {})}
                  for c in cards["chips"]],
        "configs": [dict(e, memory_type=by_id[e["chip_id"]]["memory_type"]) for e in index],
    }


def llmfit_windows() -> dict:
    r = json.loads((DATA / "llmfit_rankings_windows.json").read_text(encoding="utf-8"))
    return {k: r[k] for k in ("about", "not_tested", "llmfit_version", "created")} | {
        "profiles": {p: {"ok": v["ok"], "models": {m: {"score": s["score"], "use_case": s["use_case"]}
                                                   for m, s in v["models"].items()}}
                     for p, v in r["profiles"].items()}}


def our_rankings(name: str):
    """The part of a model_rank/output/ ranking the website shows: rank and score per computer."""
    path = ROOT / "model_rank" / "output" / name
    if not path.exists():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))
    return {
        "about": "Our own ranking (model_rank/): quality from benchmarks merged by whichllm, speed only as a floor. "
                 f"Made from model_rank/output/{name} by tools/build_site.py.",
        "created": r["created"],
        **({"whichllm_version": r["inputs"]["whichllm_version_code"],
            "benchmark_index_built_at": r["inputs"]["whichllm_index_built_at"]}
           if "whichllm_version_code" in r["inputs"] else {"not_tested": r["not_tested"]}),
        "profiles": {p: {"ranked": {x["model"]: [x["rank"], x["score"]] for x in rows},
                         "unranked": [x["model"] for x in r["unranked"].get(p, [])]}
                     for p, rows in r["profiles"].items()},
    }


def compact(name: str, data: dict) -> None:
    (OUT / name).write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATA / "models.json", OUT / "models.json")
    (OUT / "macs.json").write_text(json.dumps(macs(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    rankings = DATA / "llmfit_rankings.json"
    if rankings.exists():
        shutil.copyfile(rankings, OUT / "llmfit_rankings.json")
        print("copied llmfit_rankings.json")
    else:
        print("no data/llmfit_rankings.json yet: run tools/rank_all_macs.py on a Mac with llmfit; "
              "until then the website lists models by size")
    for name in ("rankings.json", "rankings_windows.json"):
        ours = our_rankings(name)
        if ours:
            compact(f"our_{name}", ours)
            print(f"wrote our_{name} (from model_rank/output/{name})")
    (OUT / "windows.json").write_text(json.dumps(windows(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    compact("llmfit_rankings_windows.json", llmfit_windows())
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
