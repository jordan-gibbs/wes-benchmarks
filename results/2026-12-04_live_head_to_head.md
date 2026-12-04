# Live Production Head-to-Head Report (`2026-12-04`)

- **Models:** Live `thalient/wes-max` vs Live Liquid `d1.3-ultra` vs Live Base Labs `Bison 31B` vs Live OpenAI `GPT-6 Luna` vs Live Anthropic `Claude Haiku 5.5` vs Live TypeSafe `Jev 1.14` (plus Liquid `d1.2-ultra` in `summary.json` — all 5 of the AA Decision Index v2.1 Top 5 Combined + Jev 1.14!)
- **Total Decisions:** `4,084` live blind API calls (`100.0%` parse success for Wes/Liquid/Bison/Luna/Jev, `99.9%` for Haiku 5.5, `seed=42`)
- **Methodology:** Bit-identical held-out Artificial Analysis Decision Index v2.1 splits + 100%-unseen Stanford ContractNLI (`presencesw/contractnli`). Zero `domain_hint` or `task_id` hints passed to Wes.

## Executive Scorecard

| Suite (Weight) | N | `Wes Max` | `d1.3-ultra` | `Bison 31B` | `GPT-6 Luna` | `Claude Haiku 5.5` | `Jev 1.14` | Delta (`Wes − d1.3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AA-Paperclip (30%) | 90 docs / 1,350 Qs | **81.84** | 63.04 | 58.21 | 55.49 | 59.68 | 55.72 | **+18.81** |
| EvalSafe-O*NET (15%) | 1,497 | 84.55 | 86.18 | **89.97** | 88.40 | 86.78 | 88.06 | -1.64 |
| When2Call (10%) | 918 | 93.11 | 93.36 | **93.76** | 76.79 | 75.88 | 84.86 | -0.24 |
| AA-Symmetry v1.1 (15%) | 640 | 87.74 | **89.32** | 86.15 | 85.74 | 75.06 | 75.16 | -1.58 |
| AA-Omniscience (15%) | 400 | 86.91 | 91.95 | 82.04 | **95.41** | 82.81 | 82.06 | -5.04 |
| HLE-MultiChoice v1.1 (15%) | 389 | **50.69** | 48.07 | 49.89 | 46.06 | 48.72 | 44.69 | **+2.62** |
| ContractNLI *(Unseen Blind)* | 150 | **84.66** | 84.23 | 84.24 | 73.21 | — | 82.79 | **+0.42** |
| **AA Decision Index v2.1 Composite** | **4,084** | **80.35** | **75.57** | **73.05** | **71.67** | **69.50** | **68.70** | **+4.78** |
| **3-Official-Public-HF Composite** *(40% wt)* | **2,804** | 73.99 | 73.68 | **75.89** | 69.62 | 69.78 | 71.00 | **+0.31** |
| **Index Brier Score** *(lower better)* | — | **0.1245** | 0.1344 | 0.1500 | 0.2166 | 0.2057 | 0.2016 | **-0.0099** |

## AA-Paperclip Breakdown by Real Document Type

| Domain | `Wes Max` AA (All-Pass) | `d1.3-ultra` AA (All-Pass) | `Bison 31B` AA (All-Pass) | `Claude Haiku 5.5` AA (All-Pass) | `Jev 1.14` AA (All-Pass) | `GPT-6 Luna` AA (All-Pass) |
|---|---:|---:|---:|---:|---:|---:|
| ArXiv papers | **88.38** (86.7%) | 60.89 (46.7%) | 57.27 (36.7%) | 57.67 (36.7%) | 54.84 (36.7%) | 52.25 (36.7%) |
| CORD receipts | **83.65** (83.3%) | 75.49 (66.7%) | 66.84 (56.7%) | 69.01 (66.7%) | 66.14 (56.7%) | 71.99 (66.7%) |
| Resumes | **73.49** (66.7%) | 52.72 (13.3%) | 50.52 (13.3%) | 52.36 (20.0%) | 46.18 (10.0%) | 42.23 (10.0%) |
