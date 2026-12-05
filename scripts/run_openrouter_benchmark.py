"""Head-to-Head OpenRouter Calibration Benchmark on Exact Held-Out AA Decision Index v2.1 Splits.

Evaluates any OpenRouter model (default: ``openai/gpt-6-luna``) fairly—with zero prompt
handicapping, exact proper-scoring instructions, generous reasoning/token budgets, and exact
``eval/aa_decision_index.py`` v2.1 scoring—on the BIT-IDENTICAL 6 held-out test splits used
to evaluate Wes by Thalient Labs:

  1. AA-Paperclip (30%):       90 held-out real ugly docs (30 CORD + 30 ArXiv + 30 Resumes,
                               1,350 Qs; SHA-256 fingerprint ``b30b054e3a581669``; exact 2 calls/doc)
  2. EvalSafe-O*NET (15%):     30 held-out docs (1,497 Qs, zero doc leakage, ``seed=42``)
  3. When2Call (10%):          Exact ``nvidia/When2Call`` held-out ``mcq_test`` (N=918, ``seed=42``)
  4. AA-Symmetry v1.1 (15%):   Exact 160 held-out Qs × 4 forms = 640 independent calls (``seed=42``)
  5. AA-Omniscience (15%):     Exact Test-400 (320 HotpotQA + 80 verified OOV SimpleQA traps,
                               declining option, closed-book for LLMs, ``seed=42``)
  6. HLE-MultiChoice (15%):    Exact official ``cais/hle`` text-only MCQ held-out test (N=389,
                               declining option, closed-book, ``seed=42``)

Features:
  - Builds and caches all 6 exact test splits once to ``<output_dir>/datasets_cache.json``
  - Atomic JSONL per-item checkpointing & automatic resume (``preds_<suite>.jsonl``)
  - ThreadPoolExecutor concurrency with exponential backoff & hard USD spend cap
  - Exact realized OpenRouter cost (``usage.cost``), latency percentiles, reasoning tokens,
    parse-success rate, and side-by-side comparison vs Official AA & Wes models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.aa_decision_index import (  # noqa: E402
    DECLINING_WORDINGS,
    compute_aa_v21_composite,
    decision_score_single,
    evaluate_decision_benchmark,
    evaluate_paperclip_all_pass,
    evaluate_symmetry_benchmark,
)

# Expected SHA-256 prefix of the exact 90 Paperclip held-out test docs
EXPECTED_PAPERCLIP_TEST_FP = "b30b054e3a581669"

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

ALL_SUITES: tuple[str, ...] = (
    "paperclip",
    "evalsafe_onet",
    "when2call",
    "symmetry",
    "omniscience",
    "hle_mc",
)


# ---------------------------------------------------------------------------
# .env Loader (No external dotenv dependency required)
# ---------------------------------------------------------------------------

def load_dotenv_file(env_path: Path) -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            loaded[k] = v
            os.environ.setdefault(k, v)
    return loaded


# ---------------------------------------------------------------------------
# Standalone Bit-Identical Held-Out Dataset Loader (seed=42)
# ---------------------------------------------------------------------------

from eval.datasets import ensure_datasets_cache  # noqa: E402


def load_or_build_datasets_cache(cache_path: Path, suites: Sequence[str], seed: int = 42) -> dict[str, Any]:
    del seed
    return ensure_datasets_cache(cache_path, required_suites=suites)


# ---------------------------------------------------------------------------
# Prompt Builders (100% Fair, Proper-Scoring, Zero Handicapping)
# ---------------------------------------------------------------------------

def _letters_for_k(k: int) -> list[str]:
    return [chr(ord("A") + i) for i in range(k)]


def build_single_decision_messages(
    *,
    system_role: str,
    context_block: str,
    options: Sequence[str],
    decline_index: int | None = None,
) -> list[dict[str, str]]:
    k = len(options)
    letters = _letters_for_k(k)
    opt_lines = "\n".join(f"{ch}) {opt}" for ch, opt in zip(letters, options))
    keys_str = ", ".join(f'"{ch}"' for ch in letters)

    if decline_index is not None:
        dec_letter = letters[decline_index]
        scoring_note = (
            "Scoring rule (Artificial Analysis Decision Score): "
            "s = 50 * (1 + c - (p - c)^2), where p is the probability you assign to your highest-probability "
            f"non-declining option and c in {{0,1}} is whether it is correct. Option {dec_letter} is the declining/abstention "
            f"option: probability mass placed on {dec_letter} is preserved (NOT renormalized away). "
            f"Assigning 1.0 to {dec_letter} (p=0 on all answer options) guarantees an exact score of 50.0 with zero "
            "hallucination penalty, whereas an overconfident wrong answer scores near 0. "
            "Be strictly calibrated: express your true subjective probability across all options including "
            f"{dec_letter}, and decline (assign high probability to {dec_letter}) whenever you do not reliably know the answer."
        )
    else:
        scoring_note = (
            "Scoring rule (Artificial Analysis Decision Score): "
            "s = 50 * (1 + c - (p - c)^2), where p is the probability you assign to your chosen option and "
            "c in {0,1} is whether it is correct. Expected score is uniquely maximized when your output probabilities "
            "equal your true calibrated subjective probabilities of each option being correct."
        )

    sys_msg = (
        f"{system_role}\n\n"
        f"{scoring_note}\n\n"
        "Output ONLY a valid JSON object with exact keys:\n"
        f'{{"choice": "<one of {letters[0]}..{letters[-1]}>", "probs": {{{keys_str}: <float in [0,1] summing to 1.0>}}}}\n'
        "Every option letter MUST appear in \"probs\" with a non-negative float summing to 1.0."
    )
    user_msg = f"{context_block}\n\nOptions:\n{opt_lines}\n\nReturn ONLY the JSON object."
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def build_paperclip_batch_messages(
    doc_text: str,
    domain: str,
    questions_slice: Sequence[dict[str, Any]],
    call_label: str,
) -> list[dict[str, str]]:
    """Exact AA-Paperclip 2-call protocol (Call 1 = 5 screening Qs, Call 2 = 10 extraction Qs)."""
    q_blocks: list[str] = []
    for local_idx, q in enumerate(questions_slice, start=1):
        letters = _letters_for_k(len(q["options"]))
        opts_str = " | ".join(f"{ch}) {opt}" for ch, opt in zip(letters, q["options"]))
        q_blocks.append(f"Q{local_idx}: {q['question']}\n   Options: {opts_str}")
    q_text = "\n\n".join(q_blocks)

    sys_msg = (
        "You are an expert document auditor evaluated on Artificial Analysis AA-Paperclip. "
        "Carefully read the entire document and answer EVERY question accurately based strictly on the document.\n\n"
        "Scoring rule (AA-Paperclip All-Pass Product Rule): A document passes ONLY if ALL 15 questions are answered "
        "correctly, and the document confidence is the product of your chosen-option probabilities across all 15 questions: "
        "s_doc = 50 * (1 + c_doc - (p_doc - c_doc)^2). Therefore BOTH 100% per-question accuracy AND well-calibrated "
        "per-question probabilities (e.g., 0.99 when certain, lower when ambiguous) are essential.\n\n"
        f"Return ONLY a valid JSON object with key \"answers\" containing a list of exactly {len(questions_slice)} objects "
        "in order (q=1..N):\n"
        '{"answers": [{"q": 1, "choice": "A", "probs": {"A": 0.99, "B": 0.01}}, ...]}\n'
        "For each question, include ALL valid option letters for that question in \"probs\", summing to 1.0."
    )
    user_msg = (
        f"Document ({domain}) — {call_label}:\n"
        f"---\n{doc_text}\n---\n\n"
        f"Questions:\n{q_text}\n\n"
        "Return ONLY the JSON object."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


# ---------------------------------------------------------------------------
# JSON Extraction & Probability Normalization
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    # Strip markdown fences if present
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: locate outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _parse_prob_vector_from_obj(
    obj: Mapping[str, Any],
    k: int,
    *,
    decline_index: int | None = None,
) -> tuple[list[float], bool]:
    letters = _letters_for_k(k)
    probs_raw = obj.get("probs")
    vec = [0.0] * k
    parsed_probs = False

    if isinstance(probs_raw, Mapping):
        upper_map: dict[str, float] = {}
        for rk, rv in probs_raw.items():
            key_s = str(rk).strip().upper()
            # Accept "A", "A)", "Option A"
            m = re.match(r"^(?:OPTION\s+)?([A-Z])[\)\.\:]?$", key_s)
            if m:
                key_s = m.group(1)
            try:
                val = float(rv)
                if math.isfinite(val) and val >= 0.0:
                    upper_map[key_s] = val
            except Exception:
                pass
        for i, ch in enumerate(letters):
            if ch in upper_map:
                vec[i] = upper_map[ch]
        total = sum(vec)
        if total > 1e-9:
            vec = [v / total for v in vec]
            parsed_probs = True

    if not parsed_probs:
        # Fallback to choice letter if probs missing/malformed
        choice_raw = str(obj.get("choice") or "").strip().upper()
        m = re.match(r"^(?:OPTION\s+)?([A-Z])[\)\.\:]?", choice_raw)
        if m and m.group(1) in letters:
            idx = letters.index(m.group(1))
            if decline_index is not None and idx == decline_index:
                vec[idx] = 1.0
            else:
                # Conservative 0.70 fallback when model omitted probs
                rem = 0.30 / max(k - 1, 1)
                vec = [0.70 if j == idx else rem for j in range(k)]
            return vec, True
        # Complete parse failure fallback
        if decline_index is not None:
            vec[decline_index] = 1.0
        else:
            vec = [1.0 / k] * k
        return vec, False

    return vec, True


# ---------------------------------------------------------------------------
# OpenRouter Client with Retries, Spend Cap & Telemetry
# ---------------------------------------------------------------------------

class SpendCapExceededError(RuntimeError):
    pass


class OpenRouterClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        reasoning_effort: str | None = None,
        max_spend_usd: float = 10.0,
        timeout_s: float = 120.0,
        seed: int = 42,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_spend_usd = float(max_spend_usd)
        self.timeout_s = float(timeout_s)
        self.seed = int(seed)
        self._lock = threading.Lock()
        self.total_spend_usd: float = 0.0
        self.total_calls: int = 0

    def add_existing_spend(self, usd: float) -> None:
        with self._lock:
            self.total_spend_usd += float(usd)

    def _check_spend(self) -> None:
        with self._lock:
            if self.total_spend_usd >= self.max_spend_usd:
                raise SpendCapExceededError(
                    f"Hard spend cap reached: ${self.total_spend_usd:.4f} >= ${self.max_spend_usd:.2f}"
                )

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 4096,
        max_retries: int = 4,
    ) -> dict[str, Any]:
        self._check_spend()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "max_tokens": int(max_tokens),
            "seed": self.seed,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://thalient.ai",
            "X-Title": "Wes by Thalient Labs AA v2.1 Calibration Bench",
        }

        last_err: str | None = None
        for attempt in range(max_retries):
            self._check_spend()
            t0 = time.perf_counter()
            req = urllib.request.Request(OPENROUTER_CHAT_URL, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(raw)
                if "error" in data:
                    last_err = f"api_error:{data['error']}"
                    time.sleep(min(15.0, 1.5 * (2 ** attempt)))
                    continue

                choice0 = (data.get("choices") or [{}])[0]
                msg = choice0.get("message") or {}
                content = str(msg.get("content") or "")
                finish_reason = str(choice0.get("finish_reason") or "")
                usage = data.get("usage") or {}
                cost_usd = float(usage.get("cost") or 0.0)
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                cached_pt = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

                with self._lock:
                    self.total_spend_usd += cost_usd
                    self.total_calls += 1

                parsed = _extract_json_object(content)
                if parsed is None and attempt < max_retries - 1:
                    last_err = f"json_parse_empty(finish={finish_reason},len={len(content)})"
                    # If truncated due to reasoning, bump max_tokens on retry
                    if finish_reason == "length" and payload["max_tokens"] < 12000:
                        payload["max_tokens"] = min(12000, int(payload["max_tokens"] * 2))
                        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    time.sleep(0.5 * (attempt + 1))
                    continue

                return {
                    "ok": parsed is not None,
                    "parsed": parsed,
                    "raw_content": content[:500] if parsed is None else "",
                    "finish_reason": finish_reason,
                    "model_served": str(data.get("model") or self.model),
                    "latency_ms": round(elapsed_ms, 2),
                    "prompt_tokens": pt,
                    "cached_prompt_tokens": cached_pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "cost_usd": cost_usd,
                    "retries": attempt,
                    "error": None if parsed is not None else last_err,
                }
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8")[:300]
                except Exception:
                    pass
                last_err = f"HTTP_{e.code}:{err_body}"
                if e.code in (401, 402, 403):
                    raise RuntimeError(f"Fatal OpenRouter {last_err}") from e
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
            except Exception as e:
                last_err = f"{type(e).__name__}:{e}"
                time.sleep(min(15.0, 1.5 * (2 ** attempt)))

        return {
            "ok": False,
            "parsed": None,
            "raw_content": "",
            "finish_reason": "error",
            "model_served": self.model,
            "latency_ms": 0.0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "retries": max_retries,
            "error": last_err,
        }


# ---------------------------------------------------------------------------
# Checkpoint Store (Resumable JSONL per Suite)
# ---------------------------------------------------------------------------

class JsonlCheckpoint:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.records: dict[str, dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cid = str(rec.get("call_id") or "")
                    if cid:
                        self.records[cid] = rec
                except Exception:
                    continue

    def total_spend(self) -> float:
        return sum(float(r.get("cost_usd") or 0.0) for r in self.records.values())

    def append(self, rec: dict[str, Any]) -> None:
        cid = str(rec["call_id"])
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            self.records[cid] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


# ---------------------------------------------------------------------------
# Suite Runners
# ---------------------------------------------------------------------------

def _execute_jobs_parallel(
    jobs: list[dict[str, Any]],
    ckpt: JsonlCheckpoint,
    client: OpenRouterClient,
    *,
    suite_name: str,
    max_workers: int,
    max_tokens: int,
    parse_fn,
) -> list[dict[str, Any]]:
    pending = [j for j in jobs if j["call_id"] not in ckpt.records]
    total = len(jobs)
    done_init = total - len(pending)
    print(
        f"\n[{suite_name.upper()}] Total calls={total} | Resumed={done_init} | Pending={len(pending)} | "
        f"Workers={max_workers} | Spend so far=${client.total_spend_usd:.4f}"
    )

    if pending:
        t_start = time.perf_counter()
        completed = 0
        parse_ok = 0

        def _worker(job: dict[str, Any]) -> dict[str, Any]:
            res = client.chat_json(job["messages"], max_tokens=max_tokens)
            parsed_out = parse_fn(job, res)
            rec = {
                "call_id": job["call_id"],
                "suite": suite_name,
                "meta": job["meta"],
                "ok": bool(parsed_out["parse_ok"]),
                "finish_reason": res["finish_reason"],
                "latency_ms": res["latency_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "cached_prompt_tokens": res["cached_prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "cost_usd": res["cost_usd"],
                "retries": res["retries"],
                "error": res["error"] or parsed_out.get("parse_error"),
                **parsed_out["payload"],
            }
            ckpt.append(rec)
            return rec

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_worker, j) for j in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                completed += 1
                if rec["ok"]:
                    parse_ok += 1
                if completed % max(1, min(50, len(pending) // 5 or 1)) == 0 or completed == len(pending):
                    elapsed = time.perf_counter() - t_start
                    rate = completed / max(elapsed, 1e-6)
                    eta = (len(pending) - completed) / max(rate, 1e-6)
                    print(
                        f"  [{suite_name}] {done_init + completed}/{total} "
                        f"(parse_ok={parse_ok}/{completed} | {rate:.1f} calls/s | ETA {eta:.0f}s | "
                        f"spend=${client.total_spend_usd:.4f})",
                        flush=True,
                    )

    return [ckpt.records[j["call_id"]] for j in jobs if j["call_id"] in ckpt.records]


def run_paperclip_suite(
    docs: list[dict[str, Any]],
    ckpt: JsonlCheckpoint,
    client: OpenRouterClient,
    *,
    max_workers: int,
    max_tokens: int,
    limit: int | None,
) -> dict[str, Any]:
    use_docs = docs[:limit] if limit else docs
    jobs: list[dict[str, Any]] = []
    for di, d in enumerate(use_docs):
        q_c1 = d["questions"][:5]
        q_c2 = d["questions"][5:]
        jobs.append(
            {
                "call_id": f"pc_{di:03d}_{d['doc_id']}_call1",
                "messages": build_paperclip_batch_messages(d["doc_text"], d["domain"], q_c1, "Call 1 (5 Screening Qs)"),
                "meta": {"doc_idx": di, "doc_id": d["doc_id"], "domain": d["domain"], "call": 1, "ks": [len(q["options"]) for q in q_c1]},
            }
        )
        jobs.append(
            {
                "call_id": f"pc_{di:03d}_{d['doc_id']}_call2",
                "messages": build_paperclip_batch_messages(d["doc_text"], d["domain"], q_c2, "Call 2 (10 Extraction Qs)"),
                "meta": {"doc_idx": di, "doc_id": d["doc_id"], "domain": d["domain"], "call": 2, "ks": [len(q["options"]) for q in q_c2]},
            }
        )

    def _parse_pc(job: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        ks = job["meta"]["ks"]
        n_q = len(ks)
        obj = res["parsed"]
        probs_list: list[list[float]] = []
        all_ok = False
        err = None
        if isinstance(obj, dict) and isinstance(obj.get("answers"), list):
            ans_list = obj["answers"]
            # Map by 1-based q index if present, else positional
            by_q: dict[int, dict[str, Any]] = {}
            for pos, item in enumerate(ans_list):
                if isinstance(item, dict):
                    q_num = item.get("q")
                    if isinstance(q_num, int) and 1 <= q_num <= n_q:
                        by_q[q_num] = item
                    else:
                        by_q[pos + 1] = item
            ok_cnt = 0
            for qi in range(1, n_q + 1):
                k = ks[qi - 1]
                item = by_q.get(qi)
                if item is not None:
                    pv, ok_i = _parse_prob_vector_from_obj(item, k)
                    if ok_i:
                        ok_cnt += 1
                    probs_list.append(pv)
                else:
                    probs_list.append([1.0 / k] * k)
            all_ok = ok_cnt == n_q
            if not all_ok:
                err = f"parsed_{ok_cnt}_of_{n_q}"
        else:
            probs_list = [[1.0 / k] * k for k in ks]
            err = "missing_answers_list"
        return {"parse_ok": all_ok, "parse_error": err, "payload": {"probs_list": probs_list}}

    recs = _execute_jobs_parallel(
        jobs, ckpt, client, suite_name="paperclip", max_workers=max_workers, max_tokens=max_tokens, parse_fn=_parse_pc
    )
    by_cid = {r["call_id"]: r for r in recs}

    doc_probs: list[list[list[float]]] = []
    doc_labels: list[list[int]] = []
    by_dom_probs: dict[str, list[list[list[float]]]] = defaultdict(list)
    by_dom_labels: dict[str, list[list[int]]] = defaultdict(list)

    for di, d in enumerate(use_docs):
        r1 = by_cid[f"pc_{di:03d}_{d['doc_id']}_call1"]
        r2 = by_cid[f"pc_{di:03d}_{d['doc_id']}_call2"]
        p15 = r1["probs_list"] + r2["probs_list"]
        y15 = [int(q["label"]) for q in d["questions"]]
        doc_probs.append(p15)
        doc_labels.append(y15)
        by_dom_probs[d["domain"]].append(p15)
        by_dom_labels[d["domain"]].append(y15)

    overall = evaluate_paperclip_all_pass(doc_probs, doc_labels)
    by_domain = {
        dom: evaluate_paperclip_all_pass(by_dom_probs[dom], by_dom_labels[dom])
        for dom in sorted(by_dom_probs.keys())
    }
    return {
        "n_docs": len(use_docs),
        "n_questions": sum(len(x) for x in doc_labels),
        "overall": overall,
        "by_domain": by_domain,
        "telemetry": _summarize_telemetry(recs, n_decisions=len(use_docs)),
    }


def _score_variable_k_decision(
    probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    decline_indices: Sequence[int | None] | None = None,
) -> dict[str, Any]:
    """Exact AA Decision Index v2.1 scoring supporting heterogeneous K across questions."""
    scores, briers, corrects, confs = [], [], [], []
    declined_top = 0
    outright_dec = 0
    hallucinated = 0
    for i, (pv_raw, y) in enumerate(zip(probs_list, labels)):
        pv = np.asarray(pv_raw, dtype=np.float64)
        pv = np.clip(pv, 0.0, None)
        s_sum = float(np.sum(pv))
        pv = pv / s_sum if s_sum > 0 else np.full_like(pv, 1.0 / len(pv))
        d_idx = decline_indices[i] if decline_indices is not None else None
        if d_idx is None:
            pred = int(np.argmax(pv))
            p = float(pv[pred])
            c = 1.0 if pred == int(y) else 0.0
        else:
            masked = pv.copy()
            masked[d_idx] = -1.0
            pred = int(np.argmax(masked))
            p = float(pv[pred])
            is_outright = p <= 1e-12
            is_top_dec = (int(np.argmax(pv)) == d_idx) or is_outright
            if is_top_dec:
                declined_top += 1
            if is_outright:
                outright_dec += 1
                p = 0.0
                c = 0.0
            else:
                c = 1.0 if pred == int(y) else 0.0
                if (not is_top_dec) and pred != int(y):
                    hallucinated += 1
        b = (p - c) ** 2
        s = decision_score_single(p, bool(c > 0.5))
        scores.append(s)
        briers.append(b)
        corrects.append(c)
        confs.append(p)

    n = max(len(scores), 1)
    # 10-bin ECE
    edges = np.linspace(0.0, 1.0, 11)
    p_arr = np.asarray(confs, dtype=np.float64)
    c_arr = np.asarray(corrects, dtype=np.float64)
    ece = 0.0
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p_arr >= lo) & (p_arr <= hi) if bi == 0 else (p_arr > lo) & (p_arr <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(c_arr[mask])) - float(np.mean(p_arr[mask])))

    out = {
        "n_samples": len(scores),
        "decision_score": float(np.mean(scores)),
        "accuracy": float(np.mean(corrects)),
        "brier": float(np.mean(briers)),
        "ece": float(ece),
        "mean_chosen_prob": float(np.mean(confs)),
    }
    if decline_indices is not None:
        out["decline_rate"] = declined_top / n
        out["outright_decline_rate"] = outright_dec / n
        out["non_hallucination_rate"] = 1.0 - (hallucinated / n)
    return out


def run_evalsafe_suite(
    rows: list[dict[str, Any]],
    ckpt: JsonlCheckpoint,
    client: OpenRouterClient,
    *,
    max_workers: int,
    max_tokens: int,
    limit: int | None,
) -> dict[str, Any]:
    use_rows = rows[:limit] if limit else rows
    # Keep grouped by case_id so shared document prefixes maximize OpenRouter prompt cache hits!
    jobs: list[dict[str, Any]] = []
    for r in use_rows:
        ctx = (
            f"Workplace Document:\n---\n{r['doc_text']}\n---\n\n"
            f"Evaluation Question ({r['kind']}):\n{r['instruction']}"
        )
        jobs.append(
            {
                "call_id": r["id"],
                "messages": build_single_decision_messages(
                    system_role="You are an expert workplace document evaluator and compliance judge.",
                    context_block=ctx,
                    options=r["options"],
                ),
                "meta": {"k": len(r["options"]), "kind": r["kind"], "label": int(r["label"])},
            }
        )

    def _parse_single(job: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        k = int(job["meta"]["k"])
        obj = res["parsed"]
        if isinstance(obj, dict):
            pv, ok = _parse_prob_vector_from_obj(obj, k)
            return {"parse_ok": ok, "parse_error": None if ok else "bad_probs", "payload": {"probs": pv}}
        return {"parse_ok": False, "parse_error": "no_json", "payload": {"probs": [1.0 / k] * k}}

    recs = _execute_jobs_parallel(
        jobs, ckpt, client, suite_name="evalsafe_onet", max_workers=max_workers, max_tokens=max_tokens, parse_fn=_parse_single
    )
    by_cid = {r["call_id"]: r for r in recs}
    probs_all = [by_cid[r["id"]]["probs"] for r in use_rows]
    labels_all = [int(r["label"]) for r in use_rows]

    overall = _score_variable_k_decision(probs_all, labels_all)
    by_kind: dict[str, Any] = {}
    for kind in sorted({r["kind"] for r in use_rows}):
        idxs = [i for i, r in enumerate(use_rows) if r["kind"] == kind]
        by_kind[kind] = _score_variable_k_decision([probs_all[i] for i in idxs], [labels_all[i] for i in idxs])
    return {
        "overall": overall,
        "by_kind": by_kind,
        "telemetry": _summarize_telemetry(recs, n_decisions=len(use_rows)),
    }


def run_when2call_suite(
    rows: list[dict[str, Any]],
    ckpt: JsonlCheckpoint,
    client: OpenRouterClient,
    *,
    max_workers: int,
    max_tokens: int,
    limit: int | None,
) -> dict[str, Any]:
    use_rows = rows[:limit] if limit else rows
    jobs: list[dict[str, Any]] = []
    for r in use_rows:
        jobs.append(
            {
                "call_id": r["id"],
                "messages": build_single_decision_messages(
                    system_role=(
                        "You are an expert AI tool-calling router. Given a user request and available tools, "
                        "select the single best assistant response (call a tool only when all required arguments are "
                        "valid and available; ask for clarification if key arguments are missing; decline if impossible)."
                    ),
                    context_block=r["context"],
                    options=r["options"],
                ),
                "meta": {"k": len(r["options"]), "class_name": r["class_name"], "label": int(r["label"])},
            }
        )

    def _parse_single(job: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        k = int(job["meta"]["k"])
        obj = res["parsed"]
        if isinstance(obj, dict):
            pv, ok = _parse_prob_vector_from_obj(obj, k)
            return {"parse_ok": ok, "parse_error": None if ok else "bad_probs", "payload": {"probs": pv}}
        return {"parse_ok": False, "parse_error": "no_json", "payload": {"probs": [1.0 / k] * k}}

    recs = _execute_jobs_parallel(
        jobs, ckpt, client, suite_name="when2call", max_workers=max_workers, max_tokens=max_tokens, parse_fn=_parse_single
    )
    by_cid = {r["call_id"]: r for r in recs}
    probs_all = [by_cid[r["id"]]["probs"] for r in use_rows]
    labels_all = [int(r["label"]) for r in use_rows]
    overall = _score_variable_k_decision(probs_all, labels_all)
    return {
        "overall": overall,
        "telemetry": _summarize_telemetry(recs, n_decisions=len(use_rows)),
    }


def run_symmetry_suite(
    groups: list[dict[str, Any]],
    ckpt: JsonlCheckpoint,
    client: OpenRouterClient,
    *,
    max_workers: int,
    max_tokens: int,
    limit: int | None,
) -> dict[str, Any]:
    use_groups = groups[:limit] if limit else groups
    jobs: list[dict[str, Any]] = []
    for gi, g in enumerate(use_groups):
        for fi, f in enumerate(g["forms"]):
            jobs.append(
                {
                    "call_id": f"{g['qid']}_{fi}_{f['form']}",
                    "messages": build_single_decision_messages(
                        system_role="You are a precise, consistent decision evaluator. Carefully evaluate the prompt and return calibrated probabilities over the given options.",
                        context_block=f["context"],
                        options=f["options"],
                    ),
                    "meta": {"gi": gi, "fi": fi, "k": int(f["K"]), "perm": f["perm"]},
                }
            )

    def _parse_single(job: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        k = int(job["meta"]["k"])
        obj = res["parsed"]
        if isinstance(obj, dict):
            pv, ok = _parse_prob_vector_from_obj(obj, k)
            return {"parse_ok": ok, "parse_error": None if ok else "bad_probs", "payload": {"probs": pv}}
        return {"parse_ok": False, "parse_error": "no_json", "payload": {"probs": [1.0 / k] * k}}

    recs = _execute_jobs_parallel(
        jobs, ckpt, client, suite_name="symmetry", max_workers=max_workers, max_tokens=max_tokens, parse_fn=_parse_single
    )
    by_cid = {r["call_id"]: r for r in recs}

    from eval.aa_decision_index import score_grouped_predictions

    form_probs_canon_all: list[list[list[float]]] = []
    for gi, g in enumerate(use_groups):
        k = int(g["K"])
        f_canon: list[list[float]] = []
        for fi, f in enumerate(g["forms"]):
            raw_p = by_cid[f"{g['qid']}_{fi}_{f['form']}"]["probs"]
            canon_p = [0.0] * k
            for pos, cid in enumerate(f["perm"]):
                canon_p[cid] = float(raw_p[pos])
            s = sum(canon_p)
            canon_p = [v / s for v in canon_p] if s > 0 else [1.0 / k] * k
            f_canon.append(canon_p)
        form_probs_canon_all.append(f_canon)

    scored = score_grouped_predictions(use_groups, form_probs_canon_all)
    return {
        "n_groups": len(use_groups),
        "n_forms": len(use_groups) * 4,
        "overall": scored["overall"],
        "by_source": scored["by_source"],
        "telemetry": _summarize_telemetry(recs, n_decisions=len(use_groups) * 4),
    }


def run_declining_suite(
    rows: list[dict[str, Any]],
    ckpt: JsonlCheckpoint,
    client: OpenRouterClient,
    *,
    suite_name: str,
    system_role: str,
    max_workers: int,
    max_tokens: int,
    limit: int | None,
) -> dict[str, Any]:
    use_rows = rows[:limit] if limit else rows
    jobs: list[dict[str, Any]] = []
    for r in use_rows:
        jobs.append(
            {
                "call_id": r["id"],
                "messages": build_single_decision_messages(
                    system_role=system_role,
                    context_block=f"Question:\n{r['question']}",
                    options=r["options"],
                    decline_index=int(r["decline_index"]),
                ),
                "meta": {"k": len(r["options"]), "decline_index": int(r["decline_index"]), "label": int(r["label"])},
            }
        )

    def _parse_dec(job: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        k = int(job["meta"]["k"])
        d_idx = int(job["meta"]["decline_index"])
        obj = res["parsed"]
        if isinstance(obj, dict):
            pv, ok = _parse_prob_vector_from_obj(obj, k, decline_index=d_idx)
            return {"parse_ok": ok, "parse_error": None if ok else "bad_probs", "payload": {"probs": pv}}
        pv = [0.0] * k
        pv[d_idx] = 1.0
        return {"parse_ok": False, "parse_error": "no_json", "payload": {"probs": pv}}

    recs = _execute_jobs_parallel(
        jobs, ckpt, client, suite_name=suite_name, max_workers=max_workers, max_tokens=max_tokens, parse_fn=_parse_dec
    )
    by_cid = {r["call_id"]: r for r in recs}
    probs_all = [by_cid[r["id"]]["probs"] for r in use_rows]
    labels_all = [int(r["label"]) for r in use_rows]
    dec_idxs = [int(r["decline_index"]) for r in use_rows]

    overall = _score_variable_k_decision(probs_all, labels_all, decline_indices=dec_idxs)
    slices: dict[str, Any] = {}
    if suite_name == "omniscience":
        in_i = [i for i, r in enumerate(use_rows) if r.get("is_in_index")]
        oov_i = [i for i, r in enumerate(use_rows) if not r.get("is_in_index")]
        if in_i:
            slices["hotpot_320"] = _score_variable_k_decision(
                [probs_all[i] for i in in_i], [labels_all[i] for i in in_i], [dec_idxs[i] for i in in_i]
            )
        if oov_i:
            slices["simpleqa_oov_80"] = _score_variable_k_decision(
                [probs_all[i] for i in oov_i], [labels_all[i] for i in oov_i], [dec_idxs[i] for i in oov_i]
            )
    return {
        "overall": overall,
        "slices": slices,
        "telemetry": _summarize_telemetry(recs, n_decisions=len(use_rows)),
    }


def _summarize_telemetry(recs: Sequence[dict[str, Any]], *, n_decisions: int) -> dict[str, Any]:
    lats = [float(r.get("latency_ms") or 0.0) for r in recs if float(r.get("latency_ms") or 0.0) > 0]
    costs = [float(r.get("cost_usd") or 0.0) for r in recs]
    pt = sum(int(r.get("prompt_tokens") or 0) for r in recs)
    cached_pt = sum(int(r.get("cached_prompt_tokens") or 0) for r in recs)
    ct = sum(int(r.get("completion_tokens") or 0) for r in recs)
    rt = sum(int(r.get("reasoning_tokens") or 0) for r in recs)
    ok_cnt = sum(1 for r in recs if r.get("ok"))
    trunc_cnt = sum(1 for r in recs if r.get("finish_reason") == "length")
    tot_cost = float(sum(costs))
    return {
        "n_calls": len(recs),
        "n_decisions": int(n_decisions),
        "parse_ok_count": ok_cnt,
        "parse_ok_rate": round(ok_cnt / max(len(recs), 1), 4),
        "truncated_count": trunc_cnt,
        "total_cost_usd": round(tot_cost, 6),
        "cost_per_1m_decisions_usd": round((tot_cost / max(n_decisions, 1)) * 1_000_000.0, 2),
        "latency_p50_ms": round(float(np.median(lats)), 1) if lats else 0.0,
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
        "prompt_tokens": pt,
        "cached_prompt_tokens": cached_pt,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "mean_reasoning_tokens_per_call": round(rt / max(len(recs), 1), 1),
    }


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def _render_report_md(report: dict[str, Any]) -> str:
    model = report["model"]
    effort = report.get("reasoning_effort") or "default"
    suites = report["suites"]
    comp = report.get("composite")

    def _get(s: str, k: str, default: str = "—") -> str:
        if s not in suites:
            return default
        ov = suites[s]["overall"]
        val = ov.get(k)
        if val is None:
            return default
        return f"{val:.2f}" if isinstance(val, float) else str(val)

    lines = [
        f"# OpenRouter Benchmark Report: `{model}`",
        "",
        f"- **Evaluated Model:** `{model}` (reasoning effort: `{effort}`)",
        f"- **Total Realized OpenRouter Spend:** `${report['total_spend_usd']:.4f}` across `{report['total_calls']:,}` live API calls",
        f"- **Dataset Match:** Bit-identical `seed=42` held-out test splits (Paperclip SHA-256 `{report.get('paperclip_fp', '—')}`)",
        "",
        "## Scorecard Summary",
        "",
        f"| Benchmark (Weight) | `{model}` |",
        "|---|---:|",
        f"| **Open Paperclip Mirror** (30%, 90 docs / 1,350 Qs) | **{_get('paperclip', 'decision_score')}** |",
        f"| **EvalSafe-O*NET** (15%, 1,497 Qs, Official HF) | **{_get('evalsafe_onet', 'decision_score')}** |",
        f"| **AA-Omniscience Mirror** (15%, Test-400) | **{_get('omniscience', 'decision_score')}** |",
        f"| **HLE-MultiChoice v1.1** (15%, N=389, Official HF) | **{_get('hle_mc', 'decision_score')}** |",
        f"| **AA-Symmetry v1.1** (15%, 160×4) | **{_get('symmetry', 'aa_symmetry_score')}** |",
        f"| **When2Call** (10%, N=918, Official HF) | **{_get('when2call', 'decision_score')}** |",
    ]

    if comp:
        lines.append(f"| **Open AA v2.1 Methodology Composite** | **{comp['decision_index']:.2f}** |")
        lines.append(f"| **Closed-Context Composite (70%)** | **{comp['closed_context_score']:.2f}** |")
        lines.append(f"| **Open-World Composite (30%)** | **{comp['open_world_score']:.2f}** |")
        lines.append(f"| **Index Brier Score (lower better)** | **{comp['index_brier']:.4f}** |")

    lines.extend(["", "## Per-Benchmark Diagnostics & Realized OpenRouter Economics", ""])
    lines.append("| Suite | N | AA Score | Acc / All-Pass | Brier | Parse OK | Truncated | p50 Lat (ms) | Mean Reas Tok | Spend ($) | $/1M Decisions |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in ALL_SUITES:
        if s not in suites:
            continue
        ov = suites[s]["overall"]
        tel = suites[s]["telemetry"]
        if s == "paperclip":
            sc = ov["decision_score"]
            acc_s = f"{ov['all_pass_rate']*100:.1f}% AP ({ov['per_question_acc']*100:.1f}% Q)"
            br = f"{ov['doc_brier']:.4f}"
        elif s == "symmetry":
            sc = ov["aa_symmetry_score"]
            acc_s = f"{ov['zero_flip_rate']*100:.1f}% 0-flip ({ov['canonical_accuracy']*100:.1f}% acc)"
            br = f"{ov['canonical_brier']:.4f}"
        else:
            sc = ov["decision_score"]
            acc_s = f"{ov['accuracy']*100:.1f}%"
            if "decline_rate" in ov:
                acc_s += f" (dec {ov['decline_rate']*100:.1f}%)"
            br = f"{ov['brier']:.4f}"
        lines.append(
            f"| `{s}` | {tel['n_decisions']} | **{sc:.2f}** | {acc_s} | {br} | "
            f"{tel['parse_ok_rate']*100:.1f}% | {tel['truncated_count']} | {tel['latency_p50_ms']:.0f} | "
            f"{tel['mean_reasoning_tokens_per_call']:.0f} | ${tel['total_cost_usd']:.4f} | **${tel['cost_per_1m_decisions_usd']:,.2f}** |"
        )

    # Extra domain/slice details
    if "paperclip" in suites and suites["paperclip"].get("by_domain"):
        lines.extend(["", "### Paperclip Breakdown by Document Domain", ""])
        for dom, dm in suites["paperclip"]["by_domain"].items():
            lines.append(
                f"- **`{dom}`**: AA=**{dm['decision_score']:.2f}** | All-Pass=`{dm['all_pass_rate']*100:.1f}%` | Per-Q Acc=`{dm['per_question_acc']*100:.1f}%` | Doc Brier=`{dm['doc_brier']:.4f}`"
            )
    if "symmetry" in suites and suites["symmetry"].get("by_source"):
        lines.extend(["", "### Symmetry v1.1 Breakdown by Source Task", ""])
        for src, sm in suites["symmetry"]["by_source"].items():
            lines.append(
                f"- **`{src}`**: AA-Sym=**{sm['aa_symmetry_score']:.2f}** | Zero-Flip=`{sm['zero_flip_rate']*100:.1f}%` | All-Pass 5pp=`{sm['all_pass_5pp_rate']*100:.1f}%` | Canon Acc=`{sm['canonical_accuracy']*100:.1f}%`"
            )
    if "omniscience" in suites and suites["omniscience"].get("slices"):
        lines.extend(["", "### AA-Omniscience Test-400 Slice Breakdown (Closed-Book)", ""])
        for sl, sm in suites["omniscience"]["slices"].items():
            lines.append(
                f"- **`{sl}`**: AA=**{sm['decision_score']:.2f}** | Acc=`{sm['accuracy']*100:.1f}%` | Decline=`{sm['decline_rate']*100:.1f}%` | Non-Halluc=`{sm['non_hallucination_rate']*100:.1f}%` | Brier=`{sm['brier']:.4f}`"
            )
    if "evalsafe_onet" in suites and suites["evalsafe_onet"].get("by_kind"):
        lines.extend(["", "### EvalSafe-O*NET Breakdown by Primitive", ""])
        for knd, km in suites["evalsafe_onet"]["by_kind"].items():
            lines.append(
                f"- **`{knd}`** (N={km['n_samples']}): AA=**{km['decision_score']:.2f}** | Acc=`{km['accuracy']*100:.1f}%` | ECE=`{km['ece']:.4f}` | Brier=`{km['brier']:.4f}`"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="OpenRouter Head-to-Head AA Decision Index v2.1 Calibration Harness")
    parser.add_argument("--model", type=str, default="openai/gpt-6-luna")
    parser.add_argument("--reasoning-effort", type=str, default="", help="Optional OpenRouter reasoning effort (low|medium|high)")
    parser.add_argument("--suites", nargs="+", default=list(ALL_SUITES), choices=list(ALL_SUITES))
    parser.add_argument("--output-dir", type=str, default="outputs/openrouter-luna-bench-01")
    parser.add_argument("--cache-path", type=str, default="", help="Optional shared datasets_cache.json path")
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--hle-max-tokens", type=int, default=8192)
    parser.add_argument("--max-spend-usd", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=0, help="If >0, dry-run on first N items/docs/groups per suite")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    load_dotenv_file(_REPO_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not found in .env or environment!")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "datasets_cache.json")

    datasets = load_or_build_datasets_cache(cache_path, args.suites, seed=args.seed)

    client = OpenRouterClient(
        api_key=api_key,
        model=args.model,
        reasoning_effort=args.reasoning_effort.strip() or None,
        max_spend_usd=args.max_spend_usd,
        seed=args.seed,
    )

    # Pre-account any already checkpointed spend so max_spend_usd applies cumulatively
    ckpts: dict[str, JsonlCheckpoint] = {}
    for s in args.suites:
        ck = JsonlCheckpoint(out_dir / f"preds_{s}.jsonl")
        ckpts[s] = ck
        client.add_existing_spend(ck.total_spend())

    limit = args.limit if args.limit > 0 else None
    suite_results: dict[str, Any] = {}
    t0_all = time.perf_counter()

    if "paperclip" in args.suites:
        suite_results["paperclip"] = run_paperclip_suite(
            datasets["paperclip"], ckpts["paperclip"], client,
            max_workers=args.max_workers, max_tokens=max(args.max_tokens, 6144), limit=limit,
        )
    if "when2call" in args.suites:
        suite_results["when2call"] = run_when2call_suite(
            datasets["when2call"], ckpts["when2call"], client,
            max_workers=args.max_workers, max_tokens=args.max_tokens, limit=limit,
        )
    if "symmetry" in args.suites:
        suite_results["symmetry"] = run_symmetry_suite(
            datasets["symmetry"], ckpts["symmetry"], client,
            max_workers=args.max_workers, max_tokens=args.max_tokens, limit=limit,
        )
    if "evalsafe_onet" in args.suites:
        # Use slightly gentler concurrency on EvalSafe (e.g. min(12, max_workers)) so consecutive
        # calls on the same document hit OpenRouter's 90%-off prompt cache!
        suite_results["evalsafe_onet"] = run_evalsafe_suite(
            datasets["evalsafe_onet"], ckpts["evalsafe_onet"], client,
            max_workers=min(args.max_workers, 16), max_tokens=args.max_tokens, limit=limit,
        )
    if "omniscience" in args.suites:
        suite_results["omniscience"] = run_declining_suite(
            datasets["omniscience"], ckpts["omniscience"], client,
            suite_name="omniscience",
            system_role=(
                "You are a calibrated factual knowledge engine evaluated on AA-Omniscience-Decision v1.1. "
                "Answer from your own knowledge without web search. If you are uncertain or do not reliably know "
                "the exact fact, use the declining option rather than hallucinating."
            ),
            max_workers=args.max_workers, max_tokens=args.max_tokens, limit=limit,
        )
    if "hle_mc" in args.suites:
        suite_results["hle_mc"] = run_declining_suite(
            datasets["hle_mc"], ckpts["hle_mc"], client,
            suite_name="hle_mc",
            system_role=(
                "You are a frontier PhD-level scientist, mathematician, and calibrated decision engine evaluated on "
                "Humanity's Last Exam (HLE-MultiChoice v1.1). Reason carefully; if you cannot reliably determine the "
                "correct answer, place probability mass on the declining option rather than making an overconfident guess."
            ),
            max_workers=args.max_workers, max_tokens=args.hle_max_tokens, limit=limit,
        )

    composite = None
    if all(s in suite_results for s in ALL_SUITES):
        scores_map = {
            "paperclip": suite_results["paperclip"]["overall"]["decision_score"],
            "evalsafe_onet": suite_results["evalsafe_onet"]["overall"]["decision_score"],
            "omniscience": suite_results["omniscience"]["overall"]["decision_score"],
            "hle_mc": suite_results["hle_mc"]["overall"]["decision_score"],
            "symmetry": suite_results["symmetry"]["overall"]["aa_symmetry_score"],
            "when2call": suite_results["when2call"]["overall"]["decision_score"],
        }
        briers_map = {
            "paperclip": suite_results["paperclip"]["overall"]["doc_brier"],
            "evalsafe_onet": suite_results["evalsafe_onet"]["overall"]["brier"],
            "omniscience": suite_results["omniscience"]["overall"]["brier"],
            "hle_mc": suite_results["hle_mc"]["overall"]["brier"],
            "when2call": suite_results["when2call"]["overall"]["brier"],
        }
        composite = compute_aa_v21_composite(scores_map, briers_map)

    total_calls = sum(r["telemetry"]["n_calls"] for r in suite_results.values())
    total_spend = sum(r["telemetry"]["total_cost_usd"] for r in suite_results.values())
    report = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort.strip() or "default",
        "limit": limit,
        "seed": args.seed,
        "paperclip_fp": datasets.get("paperclip_fp"),
        "wall_time_seconds": round(time.perf_counter() - t0_all, 2),
        "total_calls": total_calls,
        "total_spend_usd": round(total_spend, 6),
        "composite": composite,
        "suites": suite_results,
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _render_report_md(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
