# Wes Benchmarks — Reproducible Decision Index v2.1 Evaluation Suite

Open-source, bit-identical evaluation harness for replicating live head-to-head benchmarks of **[Wes by Thalient Labs](https://wes.thalientlabs.ai)** against top decision models and frontier LLMs across **4,084 blind decisions** (6 Artificial Analysis Decision Index v2.1 methodology suites + 100%-unseen Stanford ContractNLI).

- **Website & Live Benchmarks:** [wes.thalientlabs.ai/benchmarks](https://wes.thalientlabs.ai/benchmarks)
- **Public API Base URL:** `https://api.thalientlabs.ai/v1`
- **Bit-Identical Splits Release:** [`v1.0-splits`](https://github.com/jordan-gibbs/wes-benchmarks/releases/tag/v1.0-splits) *(auto-downloaded & SHA-256 verified on first run)*
- **License:** MIT

> **Methodology Transparency Note:** This suite implements the exact Artificial Analysis Decision Index v2.1 Brier-weighted scoring formula (`eval/aa_decision_index.py`). Three suites (`EvalSafe-O*NET`, `When2Call`, `HLE-MultiChoice v1.1`) plus `ContractNLI` are official public Hugging Face test sets; `Open Paperclip Mirror` (90 real ArXiv/CORD/Resume documents) and `AA-Omniscience Mirror` are open mirrors rather than Artificial Analysis's private test sets. Because Wes includes trained specialists on ArXiv/CORD/Resumes, **we report the 3-Official-Public-HF Composite (`73.99`) and 100%-Unseen Stanford `ContractNLI` (`84.66`) alongside the full 6-suite mirror composite (`80.35`)** so you can inspect both independently.

## Live Head-to-Head Scorecard (`seed=42`, Dec 4, 2026)

Every score below was measured over live HTTPS API calls on the exact same held-out splits with zero `domain_hint` or `task_id` shortcuts:

| Benchmark (Weight) | N | Live `Wes Max` ($18/1M*) | Live `d1.3-ultra` ($133/1M) | Live `d1.2-ultra` ($133/1M) | Live `Bison 31B` ($345/1M) | Live `GPT-6 Luna` ($1,548/1M) | Live `Claude Haiku 5.5` ($6,218/1M) | Live `Jev 1.14` ($52/1M*) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **3-Official-Public-HF Composite** *(W2C+HLE+EvalSafe)* | **2,804** | 73.99 | 73.68 | 72.37 | **75.89** | 69.62 | 69.78 | 71.00 |
| **ContractNLI** *(100%-Unseen Stanford NDAs)* | 150 | **84.66** | 84.23 | **84.70** | 84.24 | 73.21 | — | 82.79 |
| **Open Paperclip Mirror** *(30%, ArXiv/CORD/Resumes)* | 90 docs / 1,350 Qs | **81.84** | 63.04 | 61.05 | 58.21 | 55.49 | 59.68 | 55.72 |
| **EvalSafe-O*NET** *(15%, Official HF)* | 1,497 | 84.55 | 86.18 | 84.52 | **89.97** | 88.40 | 86.78 | 88.06 |
| **When2Call** *(10%, Official HF)* | 918 | 93.11 | 93.36 | 93.02 | **93.76** | 76.79 | 75.88 | 84.86 |
| **AA-Symmetry v1.1** *(15%, 160×4)* | 640 | 87.74 | **89.32** | 88.06 | 86.15 | 85.74 | 75.06 | 75.16 |
| **AA-Omniscience Mirror** *(15%)* | 400 | 86.91 | 91.95 | 88.69 | 82.04 | **95.41** | 82.81 | 82.06 |
| **HLE-MultiChoice v1.1** *(15%, Official HF)* | 389 | **50.69** | 48.07 | 46.44 | 49.89 | 46.06 | 48.72 | 44.69 |
| **Open AA v2.1 Mirror Composite (100%)** | **4,084** | **80.35** | **75.57** | **73.77** | **73.05** | **71.67** | **69.50** | **68.70** |
| **Index Brier Score** *(lower better)* | — | **0.1245** | 0.1344 | 0.1348 | 0.1500 | 0.2166 | 0.2057 | 0.2016 |
| **Parse Success Rate** | — | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 99.9% | 100.0% |

> **Calibration note on `HLE-MultiChoice v1.1`:** Under Artificial Analysis Decision Index v2.1 proper Brier scoring, both `Wes Max` (**50.69**, `Brier 0.1250`, `ECE 0.0555`, `93.6%` decline rate) and `Bison 31B` (**49.89**, `Brier 0.1590`, `91.0%` decline rate) achieve top scores via calibrated abstention on unanswerable PhD-level questions rather than hallucinating guesses.
> **Pricing note (`*`):** `Wes Max` is **$18 / 1M standard decisions** (up to 4K input tokens; longer documents meter in 4K-token units). Compiled recurring workflows (`thalient/wes-nano:<adapter_id>`) run on pure CPU at **$3 / 1M decisions** (`83%` cheaper / `6×` savings).

## Replicate in 3 Commands

```bash
git clone https://github.com/jordan-gibbs/wes-benchmarks.git
cd wes-benchmarks
pip install -r requirements.txt
```

### 1. Run Live `Wes Max` (Thalient Labs)
Sign up at [wes.thalientlabs.ai](https://wes.thalientlabs.ai) ($5 free starter credits cover ~277,000 `Wes Max` calls — more than 65× the full benchmark):

```bash
export WES_API_KEY="s1_live_..."
python scripts/run_wes_benchmark.py --model thalient/wes-max --out results/wes_max
```

### 2. Run Any System One Decision API Model (Liquid `d1.3-ultra`, Base Labs `Bison 31B`, TypeSafe `Jev 1.14`)
```bash
# Liquid AI d1.3-ultra
export LIQUID_API_KEY="..."
python scripts/run_liquid_benchmark.py --model d1.3-ultra --output-dir results/d13_ultra

# Base Labs Bison 31B (Baseten, 120 RPM rate limit)
export BASETEN_API_KEY="..."
python scripts/run_liquid_benchmark.py \
  --base-url https://inference.baseten.co --model decision-models/baseten-bison-latest \
  --api-key-env BASETEN_API_KEY --input-price-per-1m 0.10 --max-workers 4 --rps 1.92 \
  --output-dir results/bison_31b

# TypeSafe Jev 1.14 (OpenRouter System One API)
export OPENROUTER_API_KEY="sk-or-..."
python scripts/run_liquid_benchmark.py \
  --base-url https://openrouter.ai/api --model "~typesafe/jev-latest" \
  --api-key-env OPENROUTER_API_KEY --input-price-per-1m 0.042 \
  --output-dir results/jev_114
```

### 3. Run Any OpenRouter Model (`anthropic/claude-haiku-5.5`, `openai/gpt-6-luna`, etc.)
```bash
export OPENROUTER_API_KEY="sk-or-..."
python scripts/run_openrouter_benchmark.py --model anthropic/claude-haiku-5.5 --out results/haiku_55
```

## Repository Structure

```text
eval/
  aa_decision_index.py          # Exact AA Decision Index v2.1 Brier-weighted scoring & dataset mirrors
scripts/
  run_wes_benchmark.py          # Live runner for api.thalientlabs.ai/v1/decide
  run_liquid_benchmark.py       # Live runner for api.liquid.ai/decisions (d1.3-ultra / d1.2-ultra)
  run_openrouter_benchmark.py   # Live runner for any OpenRouter model (Claude Haiku 5.5, GPT-6 Luna, etc.)
results/
  2026-12-04_live_head_to_head.md
  summary.json
```

## Methodology & Fairness Guarantees

1. **Bit-identical held-out splits:** All runners read the exact same deterministic `seed=42` split cache (`cache/datasets_cache.json`, Paperclip SHA-256 `b30b054e3a581669`).
2. **Official public datasets:** `nvidia/When2Call`, `typesafeAI/evalsafe-onet`, `cais/hle`, and `presencesw/contractnli` are loaded directly from Hugging Face.
3. **Zero shortcuts:** `Wes Max` receives zero `domain_hint` or `task_id` flags; every model is evaluated strictly black-box over public HTTPS.
4. **Proper scoring (Brier calibration):** Following Artificial Analysis Decision Index v2.1, overconfident wrong answers are heavily penalized by Brier score, and abstention suites (`AA-Omniscience`, `HLE-MultiChoice`) reward calibrated declining when uncertain.
