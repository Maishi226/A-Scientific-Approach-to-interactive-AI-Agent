# Our ranking vs llmfit's

Inputs: output/rankings.json (2026-12-16), ctx_tool data/llmfit_rankings.json (llmfit 1.1.22).

## Agreement (Spearman rank correlation, models both rank)

58 Macs: mean 0.032, min -0.635, max 0.313.

| Mac | ranked by us | ranked by both | Spearman |
|---|---|---|---|
| apple-m1-8gb | 47 | 46 | -0.591 |
| apple-m1-16gb | 74 | 74 | -0.073 |
| apple-m1-pro-16gb | 74 | 74 | -0.006 |
| apple-m1-pro-32gb | 105 | 105 | -0.02 |
| apple-m1-max-32gb | 105 | 105 | 0.142 |
| apple-m1-max-64gb | 114 | 114 | 0.151 |
| apple-m1-ultra-64gb | 114 | 114 | 0.191 |
| apple-m1-ultra-128gb | 122 | 121 | 0.157 |
| apple-m2-8gb | 47 | 46 | -0.635 |
| apple-m2-16gb | 74 | 74 | -0.121 |
| apple-m2-24gb | 83 | 83 | -0.046 |
| apple-m2-pro-16gb | 74 | 74 | -0.006 |
| apple-m2-pro-32gb | 105 | 105 | -0.02 |
| apple-m2-max-32gb | 105 | 105 | 0.142 |
| apple-m2-max-64gb | 114 | 114 | 0.151 |
| apple-m2-max-96gb | 119 | 118 | 0.188 |
| apple-m2-ultra-64gb | 114 | 114 | 0.191 |
| apple-m2-ultra-128gb | 122 | 121 | 0.157 |
| apple-m2-ultra-192gb | 123 | 122 | 0.145 |
| apple-m3-8gb | 47 | 46 | -0.635 |
| apple-m3-16gb | 74 | 74 | -0.121 |
| apple-m3-24gb | 83 | 83 | -0.046 |
| apple-m3-pro-18gb | 74 | 74 | -0.066 |
| apple-m3-pro-36gb | 106 | 106 | -0.018 |
| apple-m3-max-30gpu-36gb | 106 | 106 | 0.03 |
| apple-m3-max-30gpu-96gb | 119 | 118 | 0.128 |
| apple-m3-max-40gpu-48gb | 108 | 108 | 0.114 |
| apple-m3-max-40gpu-64gb | 114 | 114 | 0.151 |
| apple-m3-max-40gpu-128gb | 122 | 121 | 0.189 |
| apple-m3-ultra-96gb | 119 | 118 | 0.181 |
| apple-m3-ultra-256gb | 123 | 122 | 0.173 |
| apple-m3-ultra-512gb | 125 | 123 | 0.205 |
| apple-m4-16gb | 74 | 74 | -0.171 |
| apple-m4-24gb | 83 | 83 | -0.103 |
| apple-m4-32gb | 105 | 105 | 0.016 |
| apple-m4-pro-24gb | 83 | 83 | 0.025 |
| apple-m4-pro-48gb | 108 | 108 | -0.025 |
| apple-m4-pro-64gb | 114 | 114 | 0.069 |
| apple-m4-max-32gpu-36gb | 106 | 106 | 0.146 |
| apple-m4-max-40gpu-48gb | 108 | 108 | 0.153 |
| apple-m4-max-40gpu-64gb | 114 | 114 | 0.124 |
| apple-m4-max-40gpu-128gb | 122 | 121 | 0.122 |
| apple-m5-16gb | 74 | 74 | -0.142 |
| apple-m5-24gb | 83 | 83 | -0.116 |
| apple-m5-32gb | 105 | 105 | -0.022 |
| apple-m5-pro-24gb | 83 | 83 | 0.086 |
| apple-m5-pro-48gb | 108 | 108 | 0.009 |
| apple-m5-pro-64gb | 114 | 114 | 0.095 |
| apple-m5-max-32gpu-36gb | 106 | 106 | 0.162 |
| apple-m5-max-40gpu-48gb | 108 | 108 | 0.185 |
| apple-m5-max-40gpu-64gb | 114 | 114 | 0.136 |
| apple-m5-max-40gpu-128gb | 122 | 121 | 0.119 |
| apple-m5-ultra-96gb | 119 | 118 | 0.276 |
| apple-m5-ultra-256gb | 123 | 122 | 0.284 |
| apple-m5-ultra-512gb | 125 | 123 | 0.313 |
| apple-m6-16gb | 74 | 74 | -0.142 |
| apple-m6-24gb | 83 | 83 | -0.096 |
| apple-m6-32gb | 105 | 105 | -0.023 |

## Biggest disagreements on apple-m4-16gb (rank among the 74 models both score)

| model | our rank | llmfit rank | our score | quality | evidence | llmfit score |
|---|---|---|---|---|---|---|
| falcon3:7b | 3 | 66 | 52.3 | 52.28 | direct | 61.7 |
| granite4.2:8b | 9 | 71 | 48.0 | 47.98 | direct | 57.9 |
| qwen2:1.5b | 66 | 4 | 17.7 | 17.74 | direct | 80.0 |
| qwen2.5-coder:1.5b | 69 | 7 | 16.9 | 16.88 | line_interp | 79.4 |
| llama3.2:1b | 63 | 2 | 20.3 | 20.33 | direct | 81.4 |
| mistral-nemo | 17 | 73 | 44.3 | 44.29 | direct | 55.5 |
| qwen2.5:1.5b | 64 | 10 | 20.0 | 19.99 | direct | 78.7 |
| qwen2.5:14b | 15 | 67 | 45.8 | 45.78 | direct | 60.7 |
| phi4 | 12 | 61 | 47.5 | 47.45 | direct | 63.6 |
| qwen3-vl:2b-instruct | 68 | 19 | 17.1 | 17.07 | base_model | 75.8 |
| qwen3:14b | 8 | 56 | 48.1 | 48.14 | direct | 65.3 |
| deepseek-r1:7b | 48 | 1 | 27.5 | 27.54 | direct | 83.3 |

## llmfit's top 10 on apple-m4-16gb, with both ranks

| model | params | our rank | llmfit rank | quality | evidence | llmfit score |
|---|---|---|---|---|---|---|
| deepseek-r1:7b | 7.62B | 48 | 1 | 27.54 | direct | 83.3 |
| llama3.2:1b | 1.24B | 63 | 2 | 20.33 | direct | 81.4 |
| deepseek-r1:8b | 8.19B | 37 | 3 | 32.41 | base_model | 80.8 |
| qwen2:1.5b | 1.54B | 66 | 4 | 17.74 | direct | 80.0 |
| gemma4:12b | 11.96B | 1 | 5 | 54.41 | direct | 79.5 |
| deepseek-r1:14b | 14.77B | 11 | 6 | 47.85 | direct | 79.5 |
| qwen2.5-coder:1.5b | 1.54B | 69 | 7 | 16.88 | line_interp | 79.4 |
| phi4-mini-reasoning | 3.84B | 52 | 8 | 26.49 | base_model | 78.8 |
| gemma4:e4b | 8.0B | 6 | 9 | 50.44 | direct | 78.7 |
| qwen2.5:1.5b | 1.54B | 64 | 10 | 19.99 | direct | 78.7 |

## Our top 10 on apple-m4-16gb, with both ranks

| model | params | our rank | llmfit rank | quality | evidence | llmfit score |
|---|---|---|---|---|---|---|
| gemma4:12b | 11.96B | 1 | 5 | 54.41 | direct | 79.5 |
| gemma4:12b-it-q4_K_M | 11.96B | 2 | 12 | 54.41 | direct | 77.7 |
| falcon3:7b | 7.46B | 3 | 66 | 52.28 | direct | 61.7 |
| qwen3.5:9b | 9.65B | 4 | 31 | 50.99 | direct | 74.5 |
| qwen3.5:9b-q4_K_M | 9.65B | 5 | 38 | 50.99 | direct | 72.6 |
| gemma4:e4b | 8.0B | 6 | 9 | 50.44 | direct | 78.7 |
| gemma4:e4b-it-q4_K_M | 8.0B | 7 | 14 | 50.44 | direct | 77.6 |
| qwen3:14b | 14.77B | 8 | 56 | 48.14 | direct | 65.3 |
| granite4.2:8b | 8.79B | 9 | 71 | 47.98 | direct | 57.9 |
| gemma3:12b | 12.19B | 10 | 27 | 47.86 | direct | 74.8 |

## Not ranked on apple-m4-16gb: no benchmark data (9)

deepseek-coder-v2:16b, gemma3n:e2b, gemma4:e2b, gemma4:e2b-it-q4_K_M, granite4:1b-h, granite4:350m, granite4:350m-h, granite4:micro, granite4:micro-h

## Check: Qwen 3.5 0.8B vs Gemma 4 12B (same runner)

Macs where both fit: 110 pairs. Ours ranks the 0.8B model below Gemma 4 12B in 110 of 110. llmfit scores the 0.8B model higher in 0 of 110 pairs it scores both.

