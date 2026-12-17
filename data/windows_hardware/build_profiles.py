"""Build llmfit hardware profiles (one JSON file per graphics card and memory size) from gpu_cards.json.

    python3 build_profiles.py                                        # writes llmfit_profiles/*.json and profiles_index.json
    python3 build_profiles.py --check ../mac_hardware/llmfit_schema.json   # also validates every profile

Same method as ../mac_hardware/build_profiles.py, with two differences:
  - total_ram_gb    GPU-usable memory = the card's memory x 0.74, the same as for Macs. Not tested on any graphics
                    card: 74% was measured only on an Apple M4 with 16GB (see "gpu_usable" in gpu_cards.json)
  - unified_memory  true, although a graphics card has its own memory. llmfit's profile format has no field for a
                    card's memory; with false, llmfit keeps the memory of the GPU in the computer it runs on. With
                    true it treats total_ram_gb as the GPU's memory, which is what we want for models that fit fully
                    on the card. Do not use these profiles for models that run partly on the CPU.

Both bandwidth fields are the card's memory bandwidth.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "llmfit_profiles"


def profile_name(chip: dict, gb: int) -> str:
    base = f"{chip['brand'].lower()}-{chip['id']}"
    return base if chip["id"].endswith((f"{gb}gb", f"{gb}gb-laptop")) else f"{base}-{gb}gb"


def verify(chips: list) -> None:
    ids = [c["id"] for c in chips]
    assert len(ids) == len(set(ids)), "duplicate id"
    for c in chips:
        rate = c["data_rate_gbps"]
        if rate is not None:
            calculated = c["memory_interface_bit"] * rate / 8
            assert abs(calculated - c["bandwidth_gbps"]) < 1, f"{c['id']}: {calculated} GB/s from the data rate"
        assert c["brand"] in ("NVIDIA", "AMD"), c["id"]
        assert (c["brand"] == "AMD") == ("ollama_windows" in c), c["id"]
        assert c["memory_sources"] and c["bandwidth_sources"] and c["bandwidth_as_written"], c["id"]


def build() -> list:
    data = json.loads((HERE / "gpu_cards.json").read_text(encoding="utf-8"))
    verify(data["chips"])
    fraction = data["gpu_usable"]["fraction"]
    OUT.mkdir(exist_ok=True)
    index = []
    for chip in data["chips"]:
        for gb in chip["memory_gb"]:
            bw = chip["bandwidth_gbps"]
            name = profile_name(chip, gb)
            usable_gb = round(gb * fraction, 2)
            profile = {
                "schema_version": 1,
                "name": name,
                "match": {"gpu_name_contains": chip["chip"]},
                "hardware": {
                    "total_ram_gb": usable_gb,
                    "unified_memory": True,
                    "gpu_memory_bandwidth_gbps": float(bw),
                    "ddr_bandwidth_gbps": float(bw),
                },
            }
            (OUT / f"{name}.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
            index.append({"profile": name, "chip_id": chip["id"], "brand": chip["brand"], "chip": chip["chip"], "form": chip["form"],
                          "bins": chip["bins"], "memory_gb": gb, "gpu_usable_gb": usable_gb,
                          "gpu_usable_measured": False, "bandwidth_gbps": bw,
                          "bandwidth_official": chip["bandwidth_official"]})
    names = [e["profile"] for e in index]
    assert len(names) == len(set(names)), "duplicate profile name"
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
    ap.add_argument("--check", metavar="SCHEMA_JSON", help="path to llmfit's hardware profile schema")
    args = ap.parse_args()
    idx = build()
    print(f"wrote {len(idx)} profiles to {OUT}")
    if args.check:
        check(Path(args.check))
