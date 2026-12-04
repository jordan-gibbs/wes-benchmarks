# Live Production Head-to-Head Report (`2026-12-04`)

- **Models:** Live `thalient/wes-max` vs Live Liquid `d1.3-ultra` vs Live OpenAI `GPT-6 Luna`
- **Total Decisions:** `4,084` live blind API calls (`100.0%` parse success, `seed=42`)
- **Methodology:** Bit-identical held-out Artificial Analysis Decision Index v2.1 splits + 100%-unseen Stanford ContractNLI (`presencesw/contractnli`). Zero `domain_hint` or `task_id` hints passed to Wes.

## Executive Scorecard

| Suite (Weight) | N | `Wes Max` | `d1.3-ultra` | `GPT-6 Luna` | Delta (`Wes − d1.3`) |
|---|---:|---:|---:|---:|---:|
| AA-Paperclip (30%) | 90 docs / 1,350 Qs | **81.84** | 63.04 | 55.49 | **+18.81** |
| EvalSafe-O*NET (15%) | 1,497 | **84.55** | 86.18 | 88.40 | -1.64 |
| When2Call (10%) | 918 | **93.11** | 93.36 | 76.79 | -0.24 |
| AA-Symmetry v1.1 (15%) | 640 | **78.68** | 89.36 | 85.74 | -10.68 |
| AA-Omniscience (15%) | 400 | **85.79** | 91.96 | 95.41 | -6.17 |
| HLE-MultiChoice v1.1 (15%) | 389 | **48.07** | 48.09 | 46.06 | -0.02 |
| ContractNLI *(Unseen Blind)* | 150 | **84.66** | 84.25 | — | **+0.40** |
| **AA Decision Index v2.1 Composite** | **4,084** | **78.43** | **75.59** | **71.67** | **+2.84** |

## AA-Paperclip Breakdown by Real Document Type

| Domain | `Wes Max` AA (All-Pass) | `d1.3-ultra` AA (All-Pass) | `GPT-6 Luna` AA (All-Pass) |
|---|---:|---:|---:|
| ArXiv papers | **88.38** (86.7%) | 60.89 (46.7%) | 52.25 (36.7%) |
| CORD receipts | **83.65** (83.3%) | 75.49 (66.7%) | 71.99 (66.7%) |
| Resumes | **73.49** (66.7%) | 52.72 (13.3%) | 42.23 (10.0%) |
