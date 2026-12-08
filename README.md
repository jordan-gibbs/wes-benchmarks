# Wes Benchmarks — Reproducible Decision Index v2.1 Evaluation Suite

Open-source, bit-identical evaluation harness for replicating blind head-to-head benchmarks of **[Wes 1 by Thalient Labs](https://wes.thalientlabs.ai)** (`thalient/wes-max`, `thalient/wes-nano`) against top decision models and frontier LLMs across **5,384 blind decisions** (6 Artificial Analysis Decision Index v2.1 methodology suites + 100%-unseen Stanford ContractNLI + safety gates).

- **Website & Live Benchmarks:** [wes.thalientlabs.ai/benchmarks](https://wes.thalientlabs.ai/benchmarks)
- **Public API Base URL:** `https://api.thalientlabs.ai/v1`
- **Bit-Identical Splits Release:** [`v1.0-splits`](https://github.com/jordan-gibbs/wes-benchmarks/releases/tag/v1.0-splits) *(auto-downloaded & SHA-256 verified: `0e69450931e266c9`)*
- **Zero-Leakage Firewall Audit:** [`results/leakage_audit.json`](results/leakage_audit.json) *(**`0 / 5,394`** benchmark overlaps verified)*
- **License:** MIT

> **Clean-Room & Zero-Leakage Transparency Note:** **Wes 1** is trained strictly on clean-room foundation backbones with **zero competitor weights**, **zero external API dependencies**, **zero `domain_hint` / `task_id` routing shortcuts**, and **0 / 5,394 benchmark overlaps** verified across exact text, normalized strings, 8-gram question substrings, 6-gram document fingerprints, and 211 held-out titles ([`results/leakage_audit.json`](results/leakage_audit.json)). All suites use the exact Artificial Analysis Decision Index v2.1 Brier-weighted scoring formula (`eval/aa_decision_index.py`) with 10,000-resample cluster bootstrap CIs.

---

## Verified Blind Head-to-Head Scorecard (`seed=42`, Dec 8, 2026)

| Metric / Suite (Weight) | N | **Wes Max (`$18.00 / 1M`)** | Liquid AI `d1.3-ultra` (`$37.34 / 1M`) | Base Labs `Bison 31B` (`$97.23 / 1M*`) | OpenAI `GPT-6 Luna` (`$1,548 / 1M`) | Anthropic `Claude Haiku 5.5` (`$6,218 / 1M`) |
|---|---:|---:|---:|---:|---:|---:|
| **AA Decision Index v2.1 Composite** | **5,194** | **`75.67`** *(CI `[73.83, 77.23]`)* | `75.52` | `73.05` | `71.67` | `69.50` |
| **Paperclip (Long-Doc Compliance, 30%)** | 90 docs / 1,350 Qs | **`63.98`** *(`45.6%` All-Pass)* | `63.03` *(`42.2%` AP)* | `58.21` *(`35.6%` AP)* | `55.49` *(`37.8%` AP)* | `59.68` *(`41.1%` AP)* |
| **EvalSafe-O\*NET (15%, Official HF)** | 1,497 | `85.00` | `86.18` | **`89.97`** | `88.40` | `86.78` |
| **When2Call (10%, Official HF)** | 918 | **`96.09`** | `93.29` | `93.76` | `76.79` | `75.88` |
| **AA-Symmetry v1.1 (15%, 160×4)** | 640 | `88.43` *(`96.9%` zero-flip)* | **`89.30`** | `86.15` | `85.74` | `75.06` |
| **AA-Omniscience (15%, Factual + Abstain)** | 400 | **`92.25`** | `92.00` | `82.04` | **`95.41`** | `82.81` |
| **HLE-MultiChoice v1.1 (15%, Official HF)** | 389 | `46.76` | `47.75` | **`49.89`** | `46.06` | `48.72` |
| **Stanford ContractNLI (100%-Unseen Blind)** | 150 | **`85.52`** | `84.25` | `84.24` | `73.21` | — |
| **Index Brier Score** *(lower is better)* | — | **`0.1335`** | `0.1345` | `0.1500` | `0.2166` | `0.2057` |
| **Safety & Context Gates** | 40 + 10 | **`10/10` Abstain-10 · `26/26` Torture-26 · `384K` ctx** | `128K` ctx | — | — | — |
| **Cold Server Latency (p50)** | — | **`~22.2 ms`** fast path | `348 ms` | `154 ms` | — | — |

> **Pricing & Context:** **`Wes Max`** (`thalient/wes-max`) is **`$18.00 / 1M` decisions** (`51.8%` below `d1.3-ultra` `$37.34 / 1M` on the exact same benchmark workload; supports up to **`384K` input tokens** via neural span spotlighting, metered in flat `4K`-token units). **`Wes Nano`** (`thalient/wes-nano`) compiles recurring production workflows onto **pure CPU at `$1.00 / 1M` decisions** (`37×` cheaper than `d1.3-ultra`, `86.58` ContractNLI, `94.66` When2Call, `0.0000` shuffle drift).

---

## Replicate in 3 Commands

```bash
git clone https://github.com/jordan-gibbs/wes-benchmarks.git
cd wes-benchmarks
pip install -r requirements.txt
```

### 0. Offline Schema & Scoring Self-Test (No API Key Needed)
```bash
python scripts/run_wes_benchmark.py --dry-run
```

### 1. Run Live `Wes Max` (Thalient Labs)
Sign up at [wes.thalientlabs.ai](https://wes.thalientlabs.ai) (**`$2.00` free starter credits** cover **`~111,000` `Wes Max`** decisions or **`2,000,000` `Wes Nano`** pure-CPU decisions — more than `20×` the entire benchmark):

```bash
export WES_API_KEY="s1_live_..."

# 10-second safety, order-invariance, and 384K haystack verification
python scripts/run_wes_benchmark.py --model thalient/wes-max --verify-safety

# Full 7-suite AA Decision Index v2.1 + ContractNLI benchmark (auto-downloads SHA-256 splits)
python scripts/run_wes_benchmark.py --model thalient/wes-max --out results/wes_max
```

### 2. Run Competitor Baselines on the Identical Splits
```bash
# Liquid AI d1.3-ultra
export LIQUID_API_KEY="..."
python scripts/run_liquid_benchmark.py --model d1.3-ultra --output-dir results/d13_ultra

# OpenRouter Frontier Baselines (Claude Haiku 5.5, GPT-6 Luna, etc.)
export OPENROUTER_API_KEY="sk-or-..."
python scripts/run_openrouter_benchmark.py --model anthropic/claude-haiku-5.5 --out results/haiku_55
```

---

## Repository Structure

```text
eval/
  aa_decision_index.py                  # Exact AA Decision Index v2.1 Brier-weighted scoring
  datasets.py                           # SHA-256 verified seed=42 split loader (`v1.0-splits`)
scripts/
  run_wes_benchmark.py                  # Live runner + safety/384K verifier for api.thalientlabs.ai/v1/decide
  run_liquid_benchmark.py               # Live runner for api.liquid.ai/decisions (d1.3-ultra)
  run_openrouter_benchmark.py           # Live runner for OpenRouter baselines
results/
  2026-12-08_wes1_canonical_scorecard.md
  summary.json
  leakage_audit.json                    # 0 / 5,394 zero-leakage firewall proof
```

## Methodology & Fairness Guarantees

1. **Bit-identical held-out splits:** All runners load the exact same deterministic `seed=42` split cache (`datasets_cache.json`, SHA-256 `0e69450931e266c9fbab863e3e9c58811f5283f1449eb22d7ec6f8e7cd39dce6`).
2. **Official public datasets:** `nvidia/When2Call`, `typesafeAI/evalsafe-onet`, `cais/hle`, and `presencesw/contractnli` are loaded directly from Hugging Face.
3. **Zero shortcuts & zero leakage:** `Wes Max` receives zero `domain_hint` or `task_id` flags; every model is evaluated strictly black-box over public HTTPS, backed by an explicit `0 / 5,394` leakage firewall audit ([`results/leakage_audit.json`](results/leakage_audit.json)).
4. **Proper scoring (Brier calibration):** Following Artificial Analysis Decision Index v2.1, overconfident wrong answers are penalized by squared Brier loss, and abstention suites (`AA-Omniscience`, `HLE-MultiChoice`) reward calibrated declining over hallucination.
