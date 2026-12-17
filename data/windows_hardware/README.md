English | [中文](README.zh-CN.md)

# Windows graphics card profiles for llmfit

One [llmfit](https://github.com/AlexsJones/llmfit) hardware profile per NVIDIA GeForce card and memory size, the
Windows counterpart of [`../mac_hardware/`](../mac_hardware/README.md). The website uses it when the visitor chooses Windows.

Checked: 2026-12-17. Covers GeForce RTX 30, 40 and 50, desktop and laptop: **49 card entries, 53 profiles.**

## Files

| File | What it is |
|---|---|
| `gpu_cards.json` | The data, with sources: per card, the memory sizes and the bandwidth, each with its page and the wording or figure there |
| `build_profiles.py` | Builds `llmfit_profiles/` from `gpu_cards.json`; `--check ../mac_hardware/llmfit_schema.json` validates them |
| `llmfit_profiles/*.json` | One llmfit profile per card and memory size, e.g. `nvidia-rtx-4060-laptop-8gb.json` |
| `profiles_index.json` | List of all profiles, linked back to their card entry |

Edit `gpu_cards.json`, then run `python3 build_profiles.py --check ../mac_hardware/llmfit_schema.json`. Do not
edit the profiles by hand.

## What is collected, compared with the Mac data

| Mac | Windows |
|---|---|
| Chip, CPU / GPU cores | Card, CUDA cores, desktop or laptop, laptop power range |
| Memory sizes (shared by CPU and GPU) | The card's own memory (VRAM), memory type, interface width |
| Memory bandwidth, official or not | The same |
| Source page and wording for every figure | The same |
| GPU-usable memory: 74%, measured on one Mac | The same 74%, **not tested on any graphics card** |

## GPU-usable memory: 74%, not tested

`gpu_usable_gb` = the card's memory × **0.74**, the same share as for Macs (decided 2026-12-17), because the rankings
are computed in advance and need one fixed figure.

- **Not tested on any graphics card.** 74% was measured only on an Apple M4 with 16 GB, where macOS sets the limit. A
  Windows PC has no such fixed limit: what is free depends on the desktop and the open apps. Every profile has
  `gpu_usable_measured: false`.
- Probably on the safe side: three PCs published by others had more free: RTX 4070 10.9 of 12.0 GiB (91%), RTX 3080 Ti
  Laptop 14.9 of 16.0 GiB (93%), RTX 5060 Ti 16GB with normal apps open 12.6 of 15.9 GB (79%). Links are in
  `gpu_cards.json`. So some models that would fit may be missing from the lists.

## Rules

- Memory sizes, memory type, interface width, CUDA cores and laptop power: **NVIDIA's own pages only.**
- Bandwidth: NVIDIA where we found it there (23 of 49 entries). The other 26 come from Tom's Hardware, TechPowerUp
  or Wikipedia and are marked `bandwidth_official: false`.
- Same name, different bandwidth → separate entries: RTX 4070, 3060 Ti, 3080, 3060, 3050.
- Where a data rate is known, the script checks interface width × data rate / 8 = bandwidth.
- NVIDIA's "effective" bandwidth for the RTX 4060 and 4060 Ti (453 and 554 GB/s) counts the cache and is not used.

## Known limits

- **`unified_memory` is `true` in the profiles**, although these cards have their own memory. llmfit's format has no
  field for a card's memory, and with `false` it uses the GPU of the computer it runs on. With `true` it takes
  `total_ram_gb` as the GPU's memory (tried with llmfit 1.1.22). Only use these profiles for models that fit fully on the card.
- **RTX 4070 GDDR6:** the 480 GB/s is our own calculation (20 Gb/s × 192 bit / 8).
- **RTX 3060 8 GB and RTX 3050 6 GB Laptop:** sources disagree; see `notes` in `gpu_cards.json`.
- **RTX 30 laptops** can have slower memory in thin models; the higher figure is stored, with a note.
- Not covered: AMD, Intel, workstation cards, RTX 20 / GTX, cards sold only in China, PCs without a graphics card.
- **Read through a tool.** Pages were read with web search and fetch tools; nobody has compared every figure by hand yet.
- The list of cards was cross-checked with [FitLLM](https://github.com/click6067-ship-it/fitllm-engine) (MIT); no
  data was copied from it.
