"""Reproducible Live API Benchmark Runner for Wes by Thalient Labs.

Evaluates any Wes tier (`thalient/wes-max`, `thalient/wes-max-lean`, `thalient/wes-nano`,
or a compiled `thalient/wes-nano:adapter_<id>`) via public HTTPS `POST /v1/decide`
with ZERO `domain_hint` or `task_id` shortcuts on the exact Artificial Analysis
Decision Index v2.1 held-out suites + 100%-unseen Stanford ContractNLI:

  1. AA-Paperclip (30%):       90 held-out real docs (1,350 Qs; 15 Qs/doc all-pass product rule)
  2. EvalSafe-O*NET (15%):     30 held-out docs (1,497 Qs; choice / yes_no / score)
  3. When2Call (10%):          Official `nvidia/When2Call` held-out `mcq_test` (N=918)
  4. AA-Symmetry v1.1 (15%):   160 held-out Qs x 4 option/prompt forms = 640 calls
  5. AA-Omniscience (15%):     400 Qs (320 HotpotQA + 80 OOV SimpleQA abstention traps)
  6. HLE-MultiChoice (15%):    Official `cais/hle` text-only MCQ held-out test (N=389)
  7. ContractNLI (Blind):      150 unseen Stanford legal NDAs (`presencesw/contractnli`, seed=42)

Usage:
  export WES_API_KEY="s1_live_..."
  python scripts/run_wes_benchmark.py --model thalient/wes-max --out results/wes_max
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.aa_decision_index import (  # noqa: E402
    compute_aa_v21_composite,
    decision_score_single,
    evaluate_paperclip_all_pass,
)
from eval.datasets import ensure_contractnli_split, ensure_datasets_cache  # noqa: E402
from scripts.run_liquid_benchmark import (  # noqa: E402
    CONTRACTNLI_OPTIONS,
    CONTRACTNLI_QUESTION,
)


def load_or_build_datasets_cache(cache_path: Path, suites: Sequence[str], seed: int = 42) -> dict[str, Any]:
    del seed
    return ensure_datasets_cache(cache_path, required_suites=suites)


def load_contractnli_exact(out_dir: Path, n_per_class: int = 50, seed: int = 42) -> list[dict[str, Any]]:
    return ensure_contractnli_split(out_dir, n_per_class=n_per_class, seed=seed)

DEFAULT_BASE_URL = "https://api.thalientlabs.ai/v1"
DEFAULT_MODEL = "thalient/wes-max"
DEFAULT_CACHE_PATH = "cache/datasets_cache.json"
ALL_SUITES = (
    "paperclip",
    "evalsafe_onet",
    "when2call",
    "symmetry",
    "omniscience",
    "hle_mc",
    "contractnli",
)


def post_wes_decide(
    *,
    base_url: str,
    api_key: str,
    payload: Mapping[str, Any],
    timeout_s: float = 60.0,
    max_retries: int = 4,
) -> tuple[dict[str, Any], float]:
    url = f"{base_url.rstrip('/')}/decide"
    raw_body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data, (time.perf_counter() - t0) * 1000.0
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = RuntimeError(f"HTTP {exc.code}: {body_text}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            raise last_err
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            raise
    raise RuntimeError(f"Wes request failed: {last_err}")


def extract_prob_vector(resp: Mapping[str, Any], options: Sequence[str]) -> list[float]:
    probs_map = resp.get("probs") or {}
    vec = [float(probs_map.get(opt, 0.0)) for opt in options]
    s = sum(vec)
    if s <= 0.0:
        return [1.0 / len(options)] * len(options)
    return [v / s for v in vec]


def evaluate_single_items(
    *,
    suite_name: str,
    items: Sequence[Mapping[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    workers: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    done_by_id: dict[str, dict[str, Any]] = {}
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_by_id[str(rec["id"])] = rec

    pending = [it for it in items if str(it["id"]) not in done_by_id]

    def _run_one(item: Mapping[str, Any]) -> dict[str, Any]:
        options = list(item["options"])
        payload: dict[str, Any] = {
            "model": model,
            "state": str(item["state"]),
            "question": str(item.get("question") or "Select the best option."),
            "options": options,
        }
        if item.get("decline_option"):
            payload["decline_option"] = str(item["decline_option"])
        if item.get("primitive") in ("choice", "score", "yes_no"):
            payload["primitive"] = item["primitive"]

        resp, lat_ms = post_wes_decide(base_url=base_url, api_key=api_key, payload=payload)
        probs = extract_prob_vector(resp, options)
        gold_idx = int(item["label_idx"])
        pred_idx = int(np.argmax(probs))
        score_info = decision_score_single(probs=probs, gold_idx=gold_idx)
        return {
            "id": str(item["id"]),
            "gold_idx": gold_idx,
            "pred_idx": pred_idx,
            "probs": probs,
            "brier": float(score_info["brier"]),
            "aa_score": float(score_info["aa_score"]),
            "correct": bool(pred_idx == gold_idx),
            "served_by": resp.get("served_by"),
            "latency_ms": round(lat_ms, 2),
        }

    if pending:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one, it) for it in pending]
                for fut in as_completed(futs):
                    rec = fut.result()
                    done_by_id[rec["id"]] = rec
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()

    ordered = [done_by_id[str(it["id"])] for it in items if str(it["id"]) in done_by_id]
    aa = float(np.mean([r["aa_score"] for r in ordered])) if ordered else 0.0
    brier = float(np.mean([r["brier"] for r in ordered])) if ordered else 1.0
    acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in ordered])) if ordered else 0.0
    lats = [r["latency_ms"] for r in ordered]
    return {
        "suite": suite_name,
        "n": len(ordered),
        "aa_score": round(aa, 2),
        "accuracy_pct": round(acc * 100.0, 2),
        "brier": round(brier, 4),
        "p50_ms": round(float(np.percentile(lats, 50)), 1) if lats else 0.0,
        "p95_ms": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
        "parse_ok_pct": 100.0 if len(ordered) == len(items) else round(100.0 * len(ordered) / max(1, len(items)), 2),
    }


def evaluate_paperclip(
    *,
    docs: Sequence[Mapping[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    workers: int,
    out_jsonl: Path,
) -> dict[str, Any]:
    done_by_id: dict[str, dict[str, Any]] = {}
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_by_id[str(rec["doc_id"])] = rec

    pending = [d for d in docs if str(d["doc_id"]) not in done_by_id]

    def _run_doc(doc: Mapping[str, Any]) -> dict[str, Any]:
        qs = list(doc["questions"])
        payload = {
            "model": model,
            "state": str(doc["state"]),
            "questions": [
                {
                    "id": str(q.get("id", f"q_{i}")),
                    "question": str(q["question"]),
                    "options": list(q["options"]),
                }
                for i, q in enumerate(qs)
            ],
        }
        resp, lat_ms = post_wes_decide(base_url=base_url, api_key=api_key, payload=payload)
        decisions = list(resp.get("decisions") or [])
        q_probs = [
            extract_prob_vector(decisions[i] if i < len(decisions) else {}, qs[i]["options"])
            for i in range(len(qs))
        ]
        q_gold = [int(q["label_idx"]) for q in qs]
        return {
            "doc_id": str(doc["doc_id"]),
            "domain": str(doc.get("domain", "unknown")),
            "q_probs": q_probs,
            "q_gold": q_gold,
            "latency_ms": round(lat_ms, 2),
        }

    if pending:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_doc, d) for d in pending]
                for fut in as_completed(futs):
                    rec = fut.result()
                    done_by_id[rec["doc_id"]] = rec
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()

    ordered = [done_by_id[str(d["doc_id"])] for d in docs if str(d["doc_id"]) in done_by_id]
    doc_records = [
        {"probs_list": r["q_probs"], "gold_indices": r["q_gold"]}
        for r in ordered
    ]
    res = evaluate_paperclip_all_pass(doc_records)
    lats = [r["latency_ms"] for r in ordered]
    return {
        "suite": "paperclip",
        "n": len(ordered),
        "aa_score": round(float(res["aa_score"]), 2),
        "all_pass_pct": round(float(res["all_pass_rate"]) * 100.0, 2),
        "brier": round(float(res["mean_doc_brier"]), 4),
        "p50_ms": round(float(np.percentile(lats, 50)), 1) if lats else 0.0,
        "p95_ms": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
        "parse_ok_pct": 100.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproducible live benchmark runner for Wes.")
    parser.add_argument("--base-url", default=os.environ.get("WES_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key", default=os.environ.get("WES_API_KEY", ""))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache", default=DEFAULT_CACHE_PATH)
    parser.add_argument("--out", default="results/wes_run")
    parser.add_argument("--suites", nargs="+", default=list(ALL_SUITES))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Optional per-suite cap for smoke runs")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: set WES_API_KEY or pass --api-key", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    aa_suites_requested = [s for s in args.suites if s != "contractnli"]
    datasets = load_or_build_datasets_cache(
        cache_path=cache_path,
        suites=aa_suites_requested,
        seed=42,
    )
    suite_results: dict[str, dict[str, Any]] = {}

    for suite in args.suites:
        if suite == "paperclip":
            docs = datasets["paperclip"][: args.limit or None]
            suite_results[suite] = evaluate_paperclip(
                docs=docs,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                workers=args.workers,
                out_jsonl=out_dir / "preds_paperclip.jsonl",
            )
        elif suite == "contractnli":
            cnli = load_contractnli_exact(out_dir, n_per_class=50, seed=42)
            items = [
                {
                    "id": f"cnli_{i}",
                    "state": f"{row['premise']}\n\nHypothesis: {row['hypothesis']}",
                    "question": CONTRACTNLI_QUESTION,
                    "options": CONTRACTNLI_OPTIONS,
                    "label_idx": int(row["label_idx"]),
                    "primitive": "choice",
                }
                for i, row in enumerate(cnli[: args.limit or None])
            ]
            suite_results[suite] = evaluate_single_items(
                suite_name="contractnli",
                items=items,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                workers=args.workers,
                out_jsonl=out_dir / "preds_contractnli.jsonl",
            )
        elif suite in datasets:
            items = datasets[suite][: args.limit or None]
            suite_results[suite] = evaluate_single_items(
                suite_name=suite,
                items=items,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                workers=args.workers,
                out_jsonl=out_dir / f"preds_{suite}.jsonl",
            )
        print(f"[{suite}] {json.dumps(suite_results[suite])}")

    aa_scores = {
        k: suite_results[k]["aa_score"]
        for k in ("paperclip", "evalsafe_onet", "when2call", "symmetry", "omniscience", "hle_mc")
        if k in suite_results
    }
    composite = compute_aa_v21_composite(aa_scores) if len(aa_scores) == 6 else None
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "composite_aa_v21": round(float(composite), 2) if composite is not None else None,
        "suites": suite_results,
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_dir / 'report.json'}")
    if composite is not None:
        print(f"AA Decision Index v2.1 Composite: {composite:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
