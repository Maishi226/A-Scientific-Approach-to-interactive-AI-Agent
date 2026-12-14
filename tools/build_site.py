"""Copy the data the website needs into docs/data/ (the website is served from docs/ by GitHub Pages).

    python3 tools/build_site.py

Writes:
  docs/data/models.json           copy of data/models.json
  docs/data/macs.json             every Mac configuration (from data/mac_hardware/), with sources
  docs/data/llmfit_rankings.json  copy of data/llmfit_rankings.json (made by tools/rank_all_macs.py), if present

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
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
