"""Build llmfit hardware profiles (one JSON file per Mac configuration) from mac_chips.json.

    python3 build_profiles.py            # writes llmfit_profiles/*.json and profiles_index.json
    python3 build_profiles.py --check    # also validates every profile against llmfit's schema.json

Each profile follows llmfit's hardware profile format (schema_version 1, see
llmfit-core/data/hardware/README.md in https://github.com/AlexsJones/llmfit):
  - total_ram_gb        the memory size Apple lists (e.g. 16 for "16GB")
  - unified_memory      true (all Apple silicon Macs)
  - gpu_memory_bandwidth_gbps and ddr_bandwidth_gbps
                        Apple's memory bandwidth; both the same, because CPU and GPU share one
                        memory pool (llmfit's own bundled apple-m3-max-128gb profile does the same)
  - gpu_compute_tflops_fp16 is left out: Apple does not publish it (llmfit's bundled Apple
    profile leaves it out too, so prefill/TTFT are reported as null instead of a guess)

llmfit's schema forbids extra keys, so the sources are not inside the profiles. They are in
mac_chips.json; profiles_index.json links every profile back to its chip entry.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "llmfit_profiles"


def profile_name(chip_id: str, gb: int) -> str:
    return f"apple-{chip_id}-{gb}gb"


def build() -> list:
    data = json.loads((HERE / "mac_chips.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    index = []
    for chip in data["chips"]:
        for gb in chip["memory_gb"]:
            bw = chip["bandwidth_gbps"]
            if bw is None:
                bw = chip["bandwidth_by_memory_gb"][str(gb)]
            name = profile_name(chip["id"], gb)
            profile = {
                "schema_version": 1,
                "name": name,
                "match": {"gpu_name_contains": chip["chip"]},
                "hardware": {
                    "total_ram_gb": float(gb),
                    "unified_memory": True,
                    "gpu_memory_bandwidth_gbps": float(bw),
                    "ddr_bandwidth_gbps": float(bw),
                },
            }
            (OUT / f"{name}.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
            index.append({"profile": name, "chip_id": chip["id"], "chip": chip["chip"], "bins": chip["bins"],
                          "memory_gb": gb, "bandwidth_gbps": bw,
                          "bandwidth_official": chip["bandwidth_official"]})
    (HERE / "profiles_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def check(schema_path: Path) -> None:
    import jsonschema
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    files = sorted(OUT.glob("*.json"))
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        jsonschema.validate(doc, schema)
        assert doc["name"] == f.stem, f"{f.name}: name must equal the file stem"
    print(f"{len(files)} profiles valid against {schema_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="SCHEMA_JSON",
                    help="path to llmfit's llmfit-core/data/hardware/schema.json")
    args = ap.parse_args()
    idx = build()
    print(f"wrote {len(idx)} profiles to {OUT}")
    if args.check:
        check(Path(args.check))
