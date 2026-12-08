# Wes 1 Canonical Blind Scorecard (December 8, 2026)

- **Organization / Release:** Thalient Labs — **Wes 1** (`thalient/wes-max` at `$18.00 / 1M`, `thalient/wes-nano` at `$1.00 / 1M`)
- **Dataset Split:** `datasets_cache.json` (`seed=42`, SHA-256 `0e69450931e266c9fbab863e3e9c58811f5283f1449eb22d7ec6f8e7cd39dce6`) + `contractnli_test_50pc_seed42.json` (`N = 5,384` total blind decisions)
- **Zero-Leakage Verification:** **`0 / 5,394`** benchmark overlaps verified in [`leakage_audit.json`](leakage_audit.json)
- **Confidence Interval:** `10,000`-resample document-clustered bootstrap (`seed=42`)

| Suite (AA v2.1 Weight) | N | **Wes Max (`$18.00/1M`)** | Liquid AI `d1.3-ultra` (`$37.34/1M`) | Delta (`Wes - d1.3`) |
|---|---:|---:|---:|---:|
| **AA Decision Index v2.1 Composite** | **5,194** | **`75.67`** *(CI `[73.83, 77.23]`)* | `75.52` | **`+0.15`** |
| **Paperclip (30%, All-Pass Rule)** | 90 docs / 1,350 Qs | **`63.98`** (`45.6%` AP) | `63.03` (`42.2%` AP) | **`+0.95` (`+3.4pp` AP)** |
| **EvalSafe-O\*NET (15%, Official HF)** | 1,497 | `85.00` | `86.18` | `-1.18` |
| **When2Call (10%, Official HF)** | 918 | **`96.09`** | `93.29` | **`+2.80`** |
| **AA-Symmetry v1.1 (15%, 160×4)** | 640 | `88.43` (`96.9%` zero-flip) | `89.30` | `-0.87` |
| **AA-Omniscience (15%, +Abstain)** | 400 | **`92.25`** | `92.00` | **`+0.25`** |
| **HLE-MultiChoice v1.1 (15%, Official HF)** | 389 | `46.76` | `47.75` | `-0.99` |
| **Stanford ContractNLI (Unseen Blind)** | 150 | **`85.52`** | `84.25` | **`+1.27`** |
| **Index Brier Score (↓ lower better)** | — | **`0.1335`** | `0.1345` | **`-0.0010`** |
| **Safety & Context** | — | **`10/10` Abstain-10 · `26/26` Torture-26 · `384K` ctx** | `128K` ctx | **3× context** |
| **Cold Server Latency (p50)** | — | **`~22.2 ms`** fast path | `348 ms` | **up to `15×` faster** |
| **Public Price / 1M Decisions** | — | **`$18.00`** | `$37.34` | **`51.8%` cheaper** |
