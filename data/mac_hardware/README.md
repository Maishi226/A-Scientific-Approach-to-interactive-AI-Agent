English | [中文](README.zh-CN.md)

# Mac hardware profiles for llmfit

One [llmfit](https://github.com/AlexsJones/llmfit) hardware profile per Apple silicon Mac configuration
(chip + memory size), so llmfit can rank models for **any** Mac, not only the Mac it runs on.
Use one with `llmfit --profile <file> recommend --json`.

Checked: 2026-12-14. Covers every Apple silicon chip sold in a Mac, M1 to M6: **23 chip entries,
58 profiles.**

## Files

| File | What it is |
|---|---|
| `mac_chips.json` | The data, with sources: per chip, the memory sizes and the bandwidth, each with its Apple page and the exact wording |
| `build_profiles.py` | Builds `llmfit_profiles/` from `mac_chips.json`; `--check llmfit_schema.json` validates them |
| `llmfit_profiles/*.json` | One llmfit profile per configuration, e.g. `apple-m4-16gb.json`, `apple-m4-max-40gpu-128gb.json` |
| `profiles_index.json` | List of all profiles, linked back to their chip entry, with memory size, GPU-usable memory and whether that was measured |
| `llmfit_schema.json` | Copy of llmfit's `llmfit-core/data/hardware/schema.json` (MIT), used only for `--check` |

Edit `mac_chips.json`, then run `python3 build_profiles.py --check llmfit_schema.json`. Do not edit the
profiles by hand.

## What a profile contains

| Field | Value | Source |
|---|---|---|
| `total_ram_gb` | **GPU-usable memory** = Apple's memory size × 0.74, e.g. 11.84 for "16GB" | Memory size: Apple Tech Specs pages. 74%: see below |
| `unified_memory` | `true` | All Apple silicon Macs |
| `gpu_memory_bandwidth_gbps` | Apple's memory bandwidth, e.g. 120 for "120GB/s" | Apple Tech Specs / Newsroom |
| `ddr_bandwidth_gbps` | Same as above (CPU and GPU share one memory pool) | Same; llmfit's own bundled `apple-m3-max-128gb` profile does the same |
| `gpu_compute_tflops_fp16` | **Left out** | Apple does not publish it. llmfit then reports prefill/TTFT as null instead of guessing (its bundled Apple profile does the same) |

llmfit's schema rejects unknown keys, so the sources cannot go inside the profiles. They are in
`mac_chips.json`.

## GPU-usable memory: 74%

On a Mac the GPU can use only part of the memory, but llmfit scores models as if all of it were usable
(a 10 GB model on a 16 GB Mac looks comfortable to llmfit, but fills 84% of what the GPU can really use).
So each profile gives llmfit the GPU-usable memory, not the whole memory.

- **Measured on one Mac only:** M4 with 16 GB, 2026-12-10. Metal's `recommendedMaxWorkingSetSize` was
  12,713,115,648 bytes = **11.84 GiB = 74%** (the same value Ollama uses).
- **Every other configuration is untested.** It uses the same 74% as a suggestion (decided 2026-12-14).
  `profiles_index.json` marks which profile is measured (`gpu_usable_measured`, only `apple-m4-16gb`).
- What to tell users: *your Mac's memory is not all usable by the GPU; we measured 74% on an M4 with 16 GB,
  have not tested other Macs, and suggest counting on about 74%.*
- Side effect: llmfit also takes this number as the system RAM. That only affects its CPU-only estimates,
  which Local Model Config Helper does not use.

## Rules

- **Only Apple's own pages** (support.apple.com Tech Specs, apple.com specs, Apple Newsroom), with one
  exception: **M1 bandwidth**. Apple never published it; 68.25 GB/s is AnandTech's figure from the memory
  type (LPDDR4X-4266, 128-bit). It is marked `bandwidth_official: false`.
- A chip is split by GPU bin only where Apple gives that bin a different bandwidth:
  M3 Max (30-core GPU 300 GB/s, 40-core 400 GB/s), M4 Max (32-core 410, 40-core 546),
  M5 Max (32-core 460, 40-core 614).
- M6's bandwidth depends on memory size: 16GB 153 GB/s, 24GB/32GB 170 GB/s (MacBook Pro and Mac mini
  pages).
- Memory sizes are every size Apple offered with that chip in any Mac, including build-to-order.

## Known limits

- **74% is measured on one Mac only** (M4, 16 GB). Apple does not publish this limit; for other Macs it
  may be higher or lower, especially for 8 GB Macs (macOS itself needs a few GB) and very large ones.
- **Rounded or unclear figures:**
  - M5 Ultra: Apple writes "1.2TB/s", stored as 1200.
  - M3 Ultra 512GB: offered at launch (Newsroom, March 2025), but the Tech Specs page now lists only
    96GB and 256GB.
  - The M6 iMac pages only say "Up to 170GB/s". Apple does not say whether the 10-core-GPU iMac with
    24GB also gets 170 GB/s; the profile uses 170 because the MacBook Pro and Mac mini pages do.
- **Read through a tool.** The pages were read with a web-fetch tool, and each figure was checked on at
  least one Apple page; most bandwidths appear on two or more. A person has not yet compared every figure
  with the page by hand.
- **When used with llmfit on your own Mac:** a profile sets memory and bandwidth, but llmfit keeps the
  host's GPU name (llmfit source, `with_profile_capacity`), so measured speeds it has for that GPU (your
  own `llmfit bench` runs, community results) can still be attached. They change only llmfit's
  `estimated_tps`, not its `score` (`annotate_measured` / `apply_local_calibration` in
  `llmfit-core/src/analysis.rs` run after the score is computed; checked at commit bfb9fc4). Local Model Config Helper uses
  only the score, so the ranking is not affected.

## Where llmfit's own built-in bandwidth table differs

llmfit guesses bandwidth from the GPU name (`gpu_memory_bandwidth_gbps()` in `llmfit-core/src/hardware.rs`,
checked at commit bfb9fc4, 2026-12-13). Where it differs from Apple:

| Chip | llmfit | Apple |
|---|---|---|
| M3 Max 30-core GPU | 400 | 300 |
| M4 Max 32-core GPU | 546 | 410 |
| M5 Max 32-core GPU | 614 | 460 |
| M3 Ultra | 800 | 819 |
| M5 | 153.6 | 153 |
| M5 Ultra | 153.6 (the name also matches the plain "m5" rule) | 1200 |
| M6 | not in the table | 153 / 170 |
| M4 Ultra | 819 | no such chip in any Mac |

That is one reason to pass a profile instead of relying on llmfit's detection.
