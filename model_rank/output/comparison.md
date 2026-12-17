# Our ranking vs llmfit's

Inputs: output/rankings.json (2026-12-17), ctx_tool data/llmfit_rankings.json (llmfit 1.1.22).

## Agreement (Spearman rank correlation, models both rank)

58 Macs: mean 0.069, min -0.596, max 0.345.

| Mac | ranked by us | ranked by both | Spearman |
|---|---|---|---|
| apple-m1-8gb | 47 | 46 | -0.539 |
| apple-m1-16gb | 74 | 74 | -0.062 |
| apple-m1-pro-16gb | 74 | 74 | 0.021 |
| apple-m1-pro-32gb | 104 | 104 | 0.025 |
| apple-m1-max-32gb | 104 | 104 | 0.174 |
| apple-m1-max-64gb | 113 | 113 | 0.214 |
| apple-m1-ultra-64gb | 113 | 113 | 0.215 |
| apple-m1-ultra-128gb | 121 | 120 | 0.187 |
| apple-m2-8gb | 47 | 46 | -0.596 |
| apple-m2-16gb | 74 | 74 | -0.093 |
| apple-m2-24gb | 83 | 83 | -0.007 |
| apple-m2-pro-16gb | 74 | 74 | 0.021 |
| apple-m2-pro-32gb | 104 | 104 | 0.025 |
| apple-m2-max-32gb | 104 | 104 | 0.174 |
| apple-m2-max-64gb | 113 | 113 | 0.214 |
| apple-m2-max-96gb | 118 | 117 | 0.267 |
| apple-m2-ultra-64gb | 113 | 113 | 0.215 |
| apple-m2-ultra-128gb | 121 | 120 | 0.187 |
| apple-m2-ultra-192gb | 122 | 121 | 0.173 |
| apple-m3-8gb | 47 | 46 | -0.596 |
| apple-m3-16gb | 74 | 74 | -0.093 |
| apple-m3-24gb | 83 | 83 | -0.007 |
| apple-m3-pro-18gb | 74 | 74 | -0.055 |
| apple-m3-pro-36gb | 105 | 105 | 0.025 |
| apple-m3-max-30gpu-36gb | 105 | 105 | 0.06 |
| apple-m3-max-30gpu-96gb | 118 | 117 | 0.221 |
| apple-m3-max-40gpu-48gb | 107 | 107 | 0.145 |
| apple-m3-max-40gpu-64gb | 113 | 113 | 0.214 |
| apple-m3-max-40gpu-128gb | 121 | 120 | 0.28 |
| apple-m3-ultra-96gb | 118 | 117 | 0.208 |
| apple-m3-ultra-256gb | 122 | 121 | 0.201 |
| apple-m3-ultra-512gb | 124 | 122 | 0.234 |
| apple-m4-16gb | 74 | 74 | -0.154 |
| apple-m4-24gb | 83 | 83 | -0.067 |
| apple-m4-32gb | 104 | 104 | 0.064 |
| apple-m4-pro-24gb | 83 | 83 | 0.036 |
| apple-m4-pro-48gb | 107 | 107 | 0.004 |
| apple-m4-pro-64gb | 113 | 113 | 0.155 |
| apple-m4-max-32gpu-36gb | 105 | 105 | 0.176 |
| apple-m4-max-40gpu-48gb | 107 | 107 | 0.177 |
| apple-m4-max-40gpu-64gb | 113 | 113 | 0.148 |
| apple-m4-max-40gpu-128gb | 121 | 120 | 0.172 |
| apple-m5-16gb | 74 | 74 | -0.118 |
| apple-m5-24gb | 83 | 83 | -0.087 |
| apple-m5-32gb | 104 | 104 | 0.024 |
| apple-m5-pro-24gb | 83 | 83 | 0.094 |
| apple-m5-pro-48gb | 107 | 107 | 0.037 |
| apple-m5-pro-64gb | 113 | 113 | 0.171 |
| apple-m5-max-32gpu-36gb | 105 | 105 | 0.195 |
| apple-m5-max-40gpu-48gb | 107 | 107 | 0.208 |
| apple-m5-max-40gpu-64gb | 113 | 113 | 0.158 |
| apple-m5-max-40gpu-128gb | 121 | 120 | 0.163 |
| apple-m5-ultra-96gb | 118 | 117 | 0.308 |
| apple-m5-ultra-256gb | 122 | 121 | 0.313 |
| apple-m5-ultra-512gb | 124 | 122 | 0.345 |
| apple-m6-16gb | 74 | 74 | -0.118 |
| apple-m6-24gb | 83 | 83 | -0.077 |
| apple-m6-32gb | 104 | 104 | 0.019 |

## Biggest disagreements on apple-m4-16gb (rank among the 74 models both score)

| model | our rank | llmfit rank | our score | quality | evidence | llmfit score |
|---|---|---|---|---|---|---|
| granite4.2:8b | 8 | 71 | 48.0 | 47.98 | direct | 57.9 |
| qwen2:1.5b | 66 | 4 | 17.7 | 17.74 | direct | 80.0 |
| qwen2.5-coder:1.5b | 69 | 7 | 16.9 | 16.88 | line_interp | 79.4 |
| llama3.2:1b | 61 | 2 | 20.3 | 20.33 | direct | 81.4 |
| qwen2.5:14b | 14 | 67 | 45.8 | 45.78 | direct | 60.7 |
| qwen2.5:1.5b | 63 | 10 | 20.0 | 19.99 | direct | 78.7 |
| phi4 | 11 | 61 | 47.5 | 47.45 | direct | 63.6 |
| qwen3:14b | 7 | 56 | 48.1 | 48.14 | direct | 65.3 |
| qwen3-vl:2b-instruct | 68 | 19 | 17.1 | 17.07 | base_model | 75.8 |
| falcon3:1b | 62 | 15 | 20.1 | 20.15 | direct | 77.6 |
| smollm2:1.7b | 64 | 17 | 19.7 | 19.74 | direct | 77.3 |
| deepseek-r1:1.5b | 65 | 18 | 18.8 | 18.82 | direct | 77.1 |

## llmfit's top 10 on apple-m4-16gb, with both ranks

| model | params | our rank | llmfit rank | quality | evidence | llmfit score |
|---|---|---|---|---|---|---|
| deepseek-r1:7b | 7.62B | 46 | 1 | 27.54 | direct | 83.3 |
| llama3.2:1b | 1.24B | 61 | 2 | 20.33 | direct | 81.4 |
| deepseek-r1:8b | 8.19B | 34 | 3 | 32.41 | base_model | 80.8 |
| qwen2:1.5b | 1.54B | 66 | 4 | 17.74 | direct | 80.0 |
| gemma4:12b | 11.96B | 1 | 5 | 54.41 | direct | 79.5 |
| deepseek-r1:14b | 14.77B | 10 | 6 | 47.85 | direct | 79.5 |
| qwen2.5-coder:1.5b | 1.54B | 69 | 7 | 16.88 | line_interp | 79.4 |
| phi4-mini-reasoning | 3.84B | 50 | 8 | 26.49 | base_model | 78.8 |
| gemma4:e4b | 8.0B | 5 | 9 | 50.44 | direct | 78.7 |
| qwen2.5:1.5b | 1.54B | 63 | 10 | 19.99 | direct | 78.7 |

## Our top 10 on apple-m4-16gb, with both ranks

| model | params | our rank | llmfit rank | quality | evidence | llmfit score |
|---|---|---|---|---|---|---|
| gemma4:12b | 11.96B | 1 | 5 | 54.41 | direct | 79.5 |
| gemma4:12b-it-q4_K_M | 11.96B | 2 | 12 | 54.41 | direct | 77.7 |
| qwen3.5:9b | 9.65B | 3 | 31 | 50.99 | direct | 74.5 |
| qwen3.5:9b-q4_K_M | 9.65B | 4 | 38 | 50.99 | direct | 72.6 |
| gemma4:e4b | 8.0B | 5 | 9 | 50.44 | direct | 78.7 |
| gemma4:e4b-it-q4_K_M | 8.0B | 6 | 14 | 50.44 | direct | 77.6 |
| qwen3:14b | 14.77B | 7 | 56 | 48.14 | direct | 65.3 |
| granite4.2:8b | 8.79B | 8 | 71 | 47.98 | direct | 57.9 |
| gemma3:12b | 12.19B | 9 | 27 | 47.86 | direct | 74.8 |
| deepseek-r1:14b | 14.77B | 10 | 6 | 47.85 | direct | 79.5 |

## Not ranked on apple-m4-16gb: no benchmark data (9)

deepseek-coder-v2:16b, gemma3n:e2b, gemma4:e2b, gemma4:e2b-it-q4_K_M, granite4:1b-h, granite4:350m, granite4:350m-h, granite4:micro, granite4:micro-h

## Check: Qwen 3.5 0.8B vs Gemma 4 12B (same runner)

Macs where both fit: 110 pairs. Ours ranks the 0.8B model below Gemma 4 12B in 110 of 110. llmfit scores the 0.8B model higher in 0 of 110 pairs it scores both.

