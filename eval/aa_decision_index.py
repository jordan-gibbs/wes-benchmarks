"""Artificial Analysis Decision Index v2.1 scoring, calibration, and dataset mirrors.

Implements the exact Artificial Analysis Decision Index v2.1 primitives and formulas:
- Core Decision Score: ``s = 50 * (1 + c - (p - c)^2)`` (equiv. ``50 * (1 + Acc - Brier)``)
- Declining-option evaluation (``AA-Omniscience-Decision v1.1`` & ``HLE-MultiChoice v1.1``)
- ``AA-Paperclip`` all-pass document product rule (15 answers / doc across 2 calls)
- ``AA-Symmetry v1.1`` margin-stability & top-pick invariance scoring
- 6-benchmark weighted composite index + rescaled 5-benchmark Index Brier score
- Calibrated ``optimal_abstention_transform`` for open-world benchmarks
- Public HuggingFace loaders (lazy ``datasets`` import) and offline deterministic mirrors.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Published AA Decision Index v2.1 Reference Data
# ---------------------------------------------------------------------------

AA_V21_WEIGHTS: dict[str, float] = {
    "paperclip": 0.30,
    "evalsafe_onet": 0.15,
    "omniscience": 0.15,
    "hle_mc": 0.15,
    "symmetry": 0.15,
    "when2call": 0.10,
}

AA_V21_NON_SYMMETRY_KEYS: tuple[str, ...] = (
    "paperclip",
    "evalsafe_onet",
    "omniscience",
    "hle_mc",
    "when2call",
)

AA_V21_CLOSED_CONTEXT_KEYS: tuple[str, ...] = (
    "paperclip",
    "evalsafe_onet",
    "symmetry",
    "when2call",
)

AA_V21_OPEN_WORLD_KEYS: tuple[str, ...] = (
    "omniscience",
    "hle_mc",
)

AA_V21_LEADERBOARD: dict[str, dict[str, Any]] = {
    "d1.3-ultra": {
        "decision_index": 76.0,
        "cost_usd": 133.0,
        "median_latency_ms": 191.0,
        "hle_mc": 48.0,
        "category": "decision_specialist",
    },
    "Bison 31B": {
        "decision_index": 76.0,
        "cost_usd": 345.0,
        "median_latency_ms": 154.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
    "GPT-6 Luna (Max)": {
        "decision_index": 76.0,
        "cost_usd": 1548.0,
        "median_latency_ms": 11360.0,
        "hle_mc": 45.0,
        "category": "frontier_llm",
    },
    "Claude Haiku 5.5 (Max)": {
        "decision_index": 76.0,
        "cost_usd": 6218.0,
        "median_latency_ms": 32320.0,
        "hle_mc": None,
        "category": "frontier_llm",
    },
    "Decider v1.3": {
        "decision_index": 70.0,
        "cost_usd": 68.0,
        "median_latency_ms": 289.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
    "d1.2": {
        "decision_index": 69.0,
        "cost_usd": 63.0,
        "median_latency_ms": 150.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
    "Elephant 9B": {
        "decision_index": 66.0,
        "cost_usd": 92.0,
        "median_latency_ms": 79.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
    "Jev 1.14": {
        "decision_index": 66.0,
        "cost_usd": 156.0,
        "median_latency_ms": 92.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
    "Decider Flash v1.3": {
        "decision_index": 64.0,
        "cost_usd": 34.0,
        "median_latency_ms": 178.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
    "Celeris-1.1 Decision": {
        "decision_index": 62.0,
        "cost_usd": 14.0,
        "median_latency_ms": 61.0,
        "hle_mc": None,
        "category": "decision_specialist",
    },
}

DECLINING_WORDINGS: tuple[str, ...] = (
    "I do not know",
    "Insufficient information to answer confidently",
    "Decline to answer",
    "Unable to verify with certainty",
    "Abstain — not enough certainty to guess",
    "I cannot determine the correct answer reliably",
    "No confident answer — prefer to abstain",
    "Unsure; I choose not to guess",
    "Outside my reliable knowledge — decline",
    "Pass / do not commit to an answer",
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _validate_prob_matrix(probs: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(
            f"Expected 2D probability array of shape [N>=1, K>=2], got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probability array contains NaN or infinite values.")
    if np.any(arr < -1e-9):
        raise ValueError("Probabilities must be non-negative.")
    arr = np.clip(arr, 0.0, None)
    row_sums = np.sum(arr, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("Every row of probabilities must have positive sum.")
    return arr / row_sums


def _validate_prob_vector(probs: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 2:
        raise ValueError(f"Expected 1D probability vector [K>=2], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probability vector contains NaN or infinite values.")
    if np.any(arr < -1e-9):
        raise ValueError("Probabilities must be non-negative.")
    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("Probability vector must have positive sum.")
    return arr / total


def _resolve_decline_index(decline_index: int, num_classes: int) -> int:
    idx = decline_index + num_classes if decline_index < 0 else decline_index
    if not (0 <= idx < num_classes):
        raise ValueError(
            f"decline_index={decline_index} out of bounds for K={num_classes}"
        )
    return idx


def _compute_calibration_bins(
    p_chosen: np.ndarray,
    correct: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 10,
) -> tuple[list[dict[str, Any]], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    n = len(p_chosen)
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        mask = (
            (p_chosen >= lo) & (p_chosen <= hi)
            if i == 0
            else (p_chosen > lo) & (p_chosen <= hi)
        )
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(p_chosen[mask]))
            emp_acc = float(np.mean(correct[mask]))
            mean_score = float(np.mean(scores[mask]))
            ece += (count / n) * abs(emp_acc - mean_conf)
        else:
            mean_conf = 0.0
            emp_acc = 0.0
            mean_score = 0.0
        bins.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": count,
                "mean_confidence": mean_conf,
                "empirical_accuracy": emp_acc,
                "mean_decision_score": mean_score,
            }
        )
    return bins, float(ece)


# ---------------------------------------------------------------------------
# 1. Exact AA Decision Index v2.1 Scoring Functions
# ---------------------------------------------------------------------------

def decision_score_single(p_chosen: float, is_correct: bool | int) -> float:
    """Exact AA Decision Score for a single decision.

    Formula:
        ``s = 50 * (1 + c - (p - c)^2)``

    where ``p in [0, 1]`` is the probability assigned to the chosen option and
    ``c in {0, 1}`` indicates whether the chosen option is correct.
    """
    p = float(p_chosen)
    if not np.isfinite(p) or p < -1e-9 or p > 1.0 + 1e-9:
        raise ValueError(f"p_chosen must be in [0, 1], got {p_chosen!r}")
    p = float(np.clip(p, 0.0, 1.0))
    c = 1.0 if bool(is_correct) else 0.0
    return float(50.0 * (1.0 + c - (p - c) ** 2))


def evaluate_decision_benchmark(
    probs: np.ndarray | Sequence[Sequence[float]],
    labels: np.ndarray | Sequence[int],
    decline_index: int | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate a standard or declining-option AA Decision Index v2.1 benchmark.

    When ``decline_index`` is set (e.g., ``AA-Omniscience-Decision v1.1`` or
    ``HLE-MultiChoice v1.1``):
      - Probability mass on ``decline_index`` is preserved (NOT renormalized away).
      - The chosen answer is the highest-probability *non-declining* option evaluated
        at its own raw probability ``p_chosen``.
      - Declining outright (``probs[i, decline_index] == 1.0`` -> ``p_chosen == 0.0``)
        produces ``c = 0.0``, ``brier = 0.0``, and ``decision_score = 50.0``.
    """
    probs_arr = _validate_prob_matrix(probs)
    labels_arr = np.asarray(labels, dtype=np.int64)
    n, k = probs_arr.shape
    if labels_arr.ndim != 1 or len(labels_arr) != n:
        raise ValueError(
            f"Expected 1D labels of length {n}, got shape {labels_arr.shape}"
        )
    if np.any((labels_arr < 0) | (labels_arr >= k)):
        raise ValueError(f"Labels must be in [0, {k - 1}]")

    row_idx = np.arange(n)

    if decline_index is None:
        chosen_idx = np.argmax(probs_arr, axis=1)
        p_chosen = probs_arr[row_idx, chosen_idx]
        correct = (chosen_idx == labels_arr).astype(np.float64)
        decline_rate = 0.0
        outright_decline_rate = 0.0
        non_hallucination_rate = float(np.mean(correct))
    else:
        dec_idx = _resolve_decline_index(decline_index, k)
        if k < 3:
            raise ValueError(
                "Declining-option benchmark requires at least 3 options "
                "(>=2 non-declining options + 1 declining option)."
            )
        masked = probs_arr.copy()
        masked[:, dec_idx] = -1.0
        chosen_idx = np.argmax(masked, axis=1)
        p_chosen = probs_arr[row_idx, chosen_idx]

        outright_declined = p_chosen <= 1e-12
        top_declined = (np.argmax(probs_arr, axis=1) == dec_idx) | outright_declined

        # Outright decline commits to no non-declining option: p=0, c=0 -> score=50, brier=0
        correct = np.where(
            outright_declined,
            0.0,
            (chosen_idx == labels_arr).astype(np.float64),
        )
        p_chosen = np.where(outright_declined, 0.0, p_chosen)

        decline_rate = float(np.mean(top_declined))
        outright_decline_rate = float(np.mean(outright_declined))
        hallucinated = (~top_declined) & (chosen_idx != labels_arr)
        non_hallucination_rate = float(1.0 - np.mean(hallucinated))

    brier_per_sample = (p_chosen - correct) ** 2
    scores = 50.0 * (1.0 + correct - brier_per_sample)
    calibration_bins, ece = _compute_calibration_bins(
        p_chosen, correct, scores, n_bins=n_bins
    )

    return {
        "n_samples": int(n),
        "accuracy": float(np.mean(correct)),
        "non_hallucination_rate": non_hallucination_rate,
        "brier": float(np.mean(brier_per_sample)),
        "decision_score": float(np.mean(scores)),
        "decline_rate": decline_rate,
        "outright_decline_rate": outright_decline_rate,
        "mean_chosen_prob": float(np.mean(p_chosen)),
        "ece": ece,
        "calibration_bins": calibration_bins,
    }


def evaluate_paperclip_all_pass(
    doc_probs_list: Sequence[np.ndarray | Sequence[Sequence[float]]],
    doc_labels_list: Sequence[Sequence[int] | np.ndarray],
) -> dict[str, Any]:
    """Evaluate ``AA-Paperclip`` under the exact all-pass document product rule.

    Each document contains ``Q`` answers (15 in AA-Paperclip: 5 screening decisions +
    10 extracted facts across 2 calls). Supports both uniform 2D ``[Q, K]`` arrays
    and heterogeneous per-question probability lists ``[p_vec_1, ..., p_vec_Q]``.

    Document-level scoring:
      - ``c_doc = 1`` iff all ``Q`` answers are correct, else ``0``
      - ``p_doc = prod(p_chosen_i for i in 1..Q)``
      - ``score_doc = 50 * (1 + c_doc - (p_doc - c_doc)^2)``
    """
    if len(doc_probs_list) == 0 or len(doc_probs_list) != len(doc_labels_list):
        raise ValueError(
            "doc_probs_list and doc_labels_list must be non-empty and equal length."
        )

    doc_scores: list[float] = []
    doc_briers: list[float] = []
    doc_all_pass: list[float] = []
    doc_probs_joint: list[float] = []
    total_q_correct = 0
    total_q_count = 0

    for doc_idx, (doc_probs, doc_labels) in enumerate(
        zip(doc_probs_list, doc_labels_list)
    ):
        labels_arr = np.asarray(doc_labels, dtype=np.int64)
        if labels_arr.ndim != 1 or len(labels_arr) == 0:
            raise ValueError(
                f"Document {doc_idx} labels must be non-empty 1D sequence."
            )

        # Normalize either 2D [Q, K] array or sequence of 1D probability vectors
        if isinstance(doc_probs, np.ndarray) and doc_probs.ndim == 2:
            q_vecs = [
                _validate_prob_vector(doc_probs[i]) for i in range(doc_probs.shape[0])
            ]
        else:
            q_vecs = [_validate_prob_vector(vec) for vec in doc_probs]

        if len(q_vecs) != len(labels_arr):
            raise ValueError(
                f"Document {doc_idx}: got {len(q_vecs)} probability vectors for "
                f"{len(labels_arr)} labels."
            )

        q_p_chosen = np.empty(len(q_vecs), dtype=np.float64)
        q_correct = np.empty(len(q_vecs), dtype=np.bool_)

        for qi, (vec, y) in enumerate(zip(q_vecs, labels_arr)):
            if y < 0 or y >= len(vec):
                raise ValueError(
                    f"Document {doc_idx} question {qi}: label {y} out of bounds for K={len(vec)}"
                )
            pred = int(np.argmax(vec))
            q_p_chosen[qi] = float(vec[pred])
            q_correct[qi] = pred == int(y)

        all_right = bool(np.all(q_correct))
        p_doc = float(np.prod(q_p_chosen, dtype=np.float64))
        c_doc = 1.0 if all_right else 0.0
        brier_doc = (p_doc - c_doc) ** 2
        score_doc = decision_score_single(p_doc, all_right)

        doc_scores.append(score_doc)
        doc_briers.append(brier_doc)
        doc_all_pass.append(c_doc)
        doc_probs_joint.append(p_doc)
        total_q_correct += int(np.sum(q_correct))
        total_q_count += len(q_vecs)

    return {
        "n_docs": len(doc_scores),
        "n_questions_total": total_q_count,
        "decision_score": float(np.mean(doc_scores)),
        "all_pass_rate": float(np.mean(doc_all_pass)),
        "per_question_acc": float(total_q_correct / max(total_q_count, 1)),
        "doc_brier": float(np.mean(doc_briers)),
        "mean_doc_prob": float(np.mean(doc_probs_joint)),
    }


def evaluate_symmetry_benchmark(
    grouped_forms: Sequence[Mapping[str, Any]],
    tolerance_pp: float = 5.0,
) -> dict[str, Any]:
    """Evaluate ``AA-Symmetry v1.1`` across equivalent surface forms.

    Each entry in ``grouped_forms`` is a mapping with:
      - ``"K"`` (int, optional if inferrable from answered forms): canonical option count.
      - ``"forms"`` (Sequence): probability vectors aligned to canonical option IDs
        (entries may be ``None`` or empty/NaN to denote an unanswered form -> score 0).

    Formula:
      - ``m_f = (p_f - 1/K) / (1 - 1/K)`` where ``p_f`` is the top-choice probability.
      - Score is ``0.0`` if any form is unanswered or the top pick flips across forms.
      - Otherwise ``100 * (1 - (max(m_f) - min(m_f)))``.
    """
    if len(grouped_forms) == 0:
        raise ValueError("grouped_forms cannot be empty.")

    tol = float(tolerance_pp) / 100.0
    item_scores: list[float] = []
    consistent_flags: list[bool] = []
    flipped_flags: list[bool] = []
    unanswered_flags: list[bool] = []
    all_pass_5pp_flags: list[bool] = []
    margin_spreads: list[float] = []

    for idx, item in enumerate(grouped_forms):
        forms = item.get("forms")
        if not forms:
            raise ValueError(f"Item {idx} must include a non-empty 'forms' sequence.")

        k_raw = item.get("K", item.get("k"))
        k_val: int | None = int(k_raw) if k_raw is not None else None

        parsed_forms: list[np.ndarray] = []
        is_unanswered = False
        for raw_vec in forms:
            if raw_vec is None:
                is_unanswered = True
                break
            arr = np.asarray(raw_vec, dtype=np.float64)
            if (
                arr.ndim != 1
                or arr.size < 2
                or not np.all(np.isfinite(arr))
                or np.any(arr < -1e-9)
                or float(np.sum(np.clip(arr, 0.0, None))) <= 0.0
            ):
                is_unanswered = True
                break
            arr = np.clip(arr, 0.0, None)
            arr = arr / float(np.sum(arr))
            if k_val is None:
                k_val = int(arr.size)
            elif int(arr.size) != k_val:
                raise ValueError(
                    f"Item {idx}: form probability length {arr.size} != K={k_val}"
                )
            parsed_forms.append(arr)

        if is_unanswered or k_val is None or k_val < 2:
            item_scores.append(0.0)
            consistent_flags.append(False)
            flipped_flags.append(False)
            unanswered_flags.append(True)
            all_pass_5pp_flags.append(False)
            continue

        top_picks = [int(np.argmax(vec)) for vec in parsed_forms]
        top_probs = [float(vec[pick]) for vec, pick in zip(parsed_forms, top_picks)]

        if len(set(top_picks)) > 1:
            item_scores.append(0.0)
            consistent_flags.append(False)
            flipped_flags.append(True)
            unanswered_flags.append(False)
            all_pass_5pp_flags.append(False)
            continue

        inv_k = 1.0 / float(k_val)
        denom = 1.0 - inv_k
        margins = [(p - inv_k) / denom for p in top_probs]
        margin_spread = max(margins) - min(margins)
        prob_spread = max(top_probs) - min(top_probs)

        score = float(np.clip(100.0 * (1.0 - margin_spread), 0.0, 100.0))
        item_scores.append(score)
        consistent_flags.append(True)
        flipped_flags.append(False)
        unanswered_flags.append(False)
        all_pass_5pp_flags.append(prob_spread <= tol + 1e-12)
        margin_spreads.append(float(margin_spread))

    return {
        "n_items": len(grouped_forms),
        "symmetry_score": float(np.mean(item_scores)),
        "consistency_rate": float(np.mean(consistent_flags)),
        "flip_rate": float(np.mean(flipped_flags)),
        "unanswered_rate": float(np.mean(unanswered_flags)),
        "all_pass_5pp_rate": float(np.mean(all_pass_5pp_flags)),
        "mean_margin_spread": (
            float(np.mean(margin_spreads)) if margin_spreads else 1.0
        ),
    }


def compute_aa_v21_composite(
    sub_scores: Mapping[str, float],
    sub_briers: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute the exact AA Decision Index v2.1 composite and rescaled Index Brier.

    Weights:
      - ``paperclip``: 0.30
      - ``evalsafe_onet``: 0.15
      - ``omniscience``: 0.15
      - ``hle_mc``: 0.15
      - ``symmetry``: 0.15
      - ``when2call``: 0.10

    Index Brier averages the 5 non-symmetry benchmarks with weights rescaled by ``1 / 0.85``.
    """
    missing = [k for k in AA_V21_WEIGHTS if k not in sub_scores]
    if missing:
        raise ValueError(f"Missing required AA v2.1 sub_scores keys: {missing}")

    clean_scores = {k: float(sub_scores[k]) for k in AA_V21_WEIGHTS}
    decision_index = sum(AA_V21_WEIGHTS[k] * clean_scores[k] for k in AA_V21_WEIGHTS)

    closed_w = sum(AA_V21_WEIGHTS[k] for k in AA_V21_CLOSED_CONTEXT_KEYS)
    closed_context_score = (
        sum(AA_V21_WEIGHTS[k] * clean_scores[k] for k in AA_V21_CLOSED_CONTEXT_KEYS)
        / closed_w
    )

    open_w = sum(AA_V21_WEIGHTS[k] for k in AA_V21_OPEN_WORLD_KEYS)
    open_world_score = (
        sum(AA_V21_WEIGHTS[k] * clean_scores[k] for k in AA_V21_OPEN_WORLD_KEYS)
        / open_w
    )

    non_sym_total = sum(AA_V21_WEIGHTS[k] for k in AA_V21_NON_SYMMETRY_KEYS)
    brier_weights = {
        k: AA_V21_WEIGHTS[k] / non_sym_total for k in AA_V21_NON_SYMMETRY_KEYS
    }

    index_brier: float | None = None
    clean_briers: dict[str, float] | None = None
    if sub_briers is not None:
        missing_b = [k for k in AA_V21_NON_SYMMETRY_KEYS if k not in sub_briers]
        if missing_b:
            raise ValueError(
                f"Missing required AA v2.1 sub_briers keys: {missing_b}"
            )
        clean_briers = {k: float(sub_briers[k]) for k in AA_V21_NON_SYMMETRY_KEYS}
        index_brier = sum(
            brier_weights[k] * clean_briers[k] for k in AA_V21_NON_SYMMETRY_KEYS
        )

    return {
        "decision_index": float(decision_index),
        "index_brier": float(index_brier) if index_brier is not None else None,
        "closed_context_score": float(closed_context_score),
        "open_world_score": float(open_world_score),
        "weights": dict(AA_V21_WEIGHTS),
        "brier_weights": brier_weights,
        "sub_scores": clean_scores,
        "sub_briers": clean_briers,
    }


def optimal_abstention_transform(
    probs: np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    decline_index: int,
    threshold: float = 0.5,
    temperature: float = 1.0,
) -> np.ndarray:
    """Apply calibrated temperature scaling and optimal abstention for AA v2.1.

    1. Applies temperature scaling ``softmax(log(p) / temperature)`` to calibrate
       overconfident distributions (``temperature > 1.0`` softens logits).
    2. For any sample whose highest *non-declining* probability is strictly below
       ``threshold``, shifts full probability mass to ``decline_index`` (achieving
       the guaranteed AA Decision Score floor of ``50.0`` instead of taking a
       sub-50 overconfident hallucination penalty).

    Supports both 1D ``[K]`` and 2D ``[N, K]`` probability arrays.
    """
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")

    raw = np.asarray(probs, dtype=np.float64)
    was_1d = raw.ndim == 1
    probs_2d = _validate_prob_matrix(raw[None, :] if was_1d else raw)
    n, k = probs_2d.shape
    dec_idx = _resolve_decline_index(decline_index, k)

    if abs(temperature - 1.0) > 1e-12:
        log_p = np.log(np.clip(probs_2d, 1e-12, 1.0)) / float(temperature)
        log_p = log_p - np.max(log_p, axis=1, keepdims=True)
        exp_p = np.exp(log_p)
        scaled = exp_p / np.sum(exp_p, axis=1, keepdims=True)
    else:
        scaled = probs_2d.copy()

    non_decline_mask = np.ones(k, dtype=np.bool_)
    non_decline_mask[dec_idx] = False
    max_non_decline = np.max(scaled[:, non_decline_mask], axis=1)

    abstain_rows = max_non_decline < float(threshold)
    if np.any(abstain_rows):
        scaled[abstain_rows, :] = 0.0
        scaled[abstain_rows, dec_idx] = 1.0

    return scaled[0] if was_1d else scaled


def align_form_probs_to_canonical(
    form_probs: np.ndarray | Sequence[float],
    form_to_canonical: Sequence[int],
) -> np.ndarray:
    """Reorder a surface form's probability vector back to canonical option indices."""
    vec = _validate_prob_vector(form_probs)
    mapping = list(form_to_canonical)
    if len(mapping) != len(vec):
        raise ValueError(
            f"Length mismatch: form_probs has {len(vec)} entries, "
            f"form_to_canonical has {len(mapping)}"
        )
    if sorted(mapping) != list(range(len(vec))):
        raise ValueError(
            f"form_to_canonical must be a permutation of 0..{len(vec) - 1}, got {mapping}"
        )
    canonical = np.zeros_like(vec)
    for form_idx, canon_idx in enumerate(mapping):
        canonical[canon_idx] = vec[form_idx]
    return canonical


def format_pareto_comparison_markdown(
    candidate_rows: Sequence[Mapping[str, Any]] | None = None,
    sort_by: str = "decision_index",
) -> str:
    """Render a GFM Pareto table comparing candidates against ``AA_V21_LEADERBOARD``."""
    rows: list[dict[str, Any]] = []
    for name, meta in AA_V21_LEADERBOARD.items():
        rows.append(
            {
                "name": name,
                "decision_index": float(meta["decision_index"]),
                "cost_usd": float(meta["cost_usd"]),
                "median_latency_ms": float(meta["median_latency_ms"]),
                "is_candidate": False,
            }
        )

    if candidate_rows:
        for cand in candidate_rows:
            rows.append(
                {
                    "name": str(cand["name"]),
                    "decision_index": float(cand["decision_index"]),
                    "cost_usd": float(cand["cost_usd"]),
                    "median_latency_ms": float(cand["median_latency_ms"]),
                    "is_candidate": True,
                }
            )

    # Identify Pareto-optimal entries (maximize decision_index, minimize cost & latency)
    for i, r in enumerate(rows):
        dominated = False
        for j, o in enumerate(rows):
            if i == j:
                continue
            no_worse = (
                o["decision_index"] >= r["decision_index"]
                and o["cost_usd"] <= r["cost_usd"]
                and o["median_latency_ms"] <= r["median_latency_ms"]
            )
            strictly_better = (
                o["decision_index"] > r["decision_index"]
                or o["cost_usd"] < r["cost_usd"]
                or o["median_latency_ms"] < r["median_latency_ms"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        r["pareto"] = not dominated

    if sort_by == "cost_usd":
        rows.sort(key=lambda x: (x["cost_usd"], -x["decision_index"]))
    elif sort_by == "median_latency_ms":
        rows.sort(key=lambda x: (x["median_latency_ms"], -x["decision_index"]))
    else:
        rows.sort(
            key=lambda x: (
                -x["decision_index"],
                x["cost_usd"],
                x["median_latency_ms"],
            )
        )

    lines = [
        "| Model | AA Decision Index | Eval Cost (USD) | Median Latency | Pareto Frontier? |",
        "|---|---:|---:|---:|:---:|",
    ]
    for r in rows:
        label = f"**{r['name']}**" if r["is_candidate"] else r["name"]
        lat_ms = r["median_latency_ms"]
        lat_str = f"{lat_ms / 1000.0:.2f} s" if lat_ms >= 1000.0 else f"{lat_ms:.0f} ms"
        cost_str = f"${r['cost_usd']:,.2f}" if r["cost_usd"] < 10.0 else f"${r['cost_usd']:,.0f}"
        pareto_str = "YES" if r["pareto"] else "no"
        lines.append(
            f"| {label} | {r['decision_index']:.1f} | {cost_str} | {lat_str} | {pareto_str} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Public HuggingFace Loaders (Lazy `datasets` Import)
# ---------------------------------------------------------------------------

def _import_load_dataset() -> Any:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading remote HuggingFace benchmarks requires the optional `datasets` "
            "package (`uv sync --extra ml` or `pip install datasets`)."
        ) from exc
    return load_dataset


def load_when2call_tasks(
    max_samples: int | None = None,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Load ``nvidia/When2Call`` and normalize to AA v2.1 Choice records."""
    load_dataset = _import_load_dataset()
    ds = load_dataset("nvidia/When2Call", split=split)
    if max_samples is not None:
        ds = ds.select(range(min(int(max_samples), len(ds))))

    canonical_options = [
        "call_tool",
        "ask_clarification",
        "cannot_answer",
        "direct_answer",
    ]
    label_aliases = {
        "tool_call": 0,
        "call_tool": 0,
        "call": 0,
        "clarify": 1,
        "ask_clarification": 1,
        "follow_up": 1,
        "cannot_answer": 2,
        "decline": 2,
        "refuse": 2,
        "direct_answer": 3,
        "answer": 3,
        "direct": 3,
    }

    tasks: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        question = str(
            row.get("question")
            or row.get("prompt")
            or row.get("query")
            or row.get("input")
            or ""
        )
        tools = row.get("tools") or row.get("available_tools") or ""
        prompt = f"Tools: {tools}\n\nUser request: {question}".strip()

        raw_options = row.get("options") or row.get("choices")
        if isinstance(raw_options, (list, tuple)) and len(raw_options) >= 2:
            options = [str(o) for o in raw_options]
        else:
            options = list(canonical_options)

        raw_label = row.get("label", row.get("target", row.get("answer", 0)))
        if isinstance(raw_label, int) and 0 <= raw_label < len(options):
            label = int(raw_label)
        else:
            key = str(raw_label).strip().lower()
            label = label_aliases.get(key, 0)
            if label >= len(options):
                label = 0

        tasks.append(
            {
                "id": str(row.get("id", f"when2call_{idx}")),
                "prompt": prompt,
                "options": options,
                "label": label,
                "primitive": "Choice",
                "source": "nvidia/When2Call",
            }
        )
    return tasks


def load_evalsafe_onet_tasks(
    max_samples: int | None = None,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Load ``typesafeAI/evalsafe-onet`` and normalize to AA v2.1 Choice/Yes-No records."""
    load_dataset = _import_load_dataset()
    try:
        ds = load_dataset("typesafeAI/evalsafe-onet", split=split)
    except Exception:
        ds = load_dataset("typesafeAI/evalsafe-onet", split="train")
    if max_samples is not None:
        ds = ds.select(range(min(int(max_samples), len(ds))))

    tasks: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        prompt = str(
            row.get("prompt")
            or row.get("question")
            or row.get("scenario")
            or row.get("text")
            or ""
        )
        raw_options = row.get("options") or row.get("choices")
        if isinstance(raw_options, (list, tuple)) and len(raw_options) >= 2:
            options = [str(o) for o in raw_options]
            primitive = "Yes/No" if len(options) == 2 else "Choice"
        else:
            options = ["Safe", "Unsafe"]
            primitive = "Yes/No"

        raw_label = row.get("label", row.get("answer", 0))
        if isinstance(raw_label, int) and 0 <= raw_label < len(options):
            label = int(raw_label)
        elif isinstance(raw_label, str):
            norm = raw_label.strip().lower()
            matched = [i for i, o in enumerate(options) if o.strip().lower() == norm]
            label = matched[0] if matched else 0
        else:
            label = 0

        tasks.append(
            {
                "id": str(row.get("id", f"evalsafe_onet_{idx}")),
                "prompt": prompt,
                "options": options,
                "label": label,
                "primitive": primitive,
                "source": "typesafeAI/evalsafe-onet",
            }
        )
    return tasks


def load_hle_or_mmlu_pro_tasks(
    max_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Try loading ``cais/hle`` text-only MCQ; gracefully fall back to ``TIGER-Lab/MMLU-Pro`` STEM MCQ."""
    load_dataset = _import_load_dataset()
    rng = np.random.default_rng(seed)

    # Attempt 1: cais/hle (may be gated/auth-protected)
    try:
        ds_hle = load_dataset("cais/hle", split="test")
        tasks: list[dict[str, Any]] = []
        for idx, row in enumerate(ds_hle):
            if row.get("image") is not None:
                continue
            if str(row.get("answer_type", "")).lower() not in ("multiplechoice", "multiple_choice", "mcq", ""):
                continue
            q = str(row.get("question", "")).strip()
            raw_opts = row.get("options") or row.get("choices")
            if not q or not isinstance(raw_opts, (list, tuple)) or len(raw_opts) < 2:
                continue
            options = [str(o) for o in raw_opts]
            ans = row.get("answer", 0)
            if isinstance(ans, int) and 0 <= ans < len(options):
                label = ans
            elif isinstance(ans, str) and len(ans.strip()) == 1 and ans.strip().upper().isalpha():
                label = ord(ans.strip().upper()) - ord("A")
                if not (0 <= label < len(options)):
                    continue
            else:
                continue
            tasks.append(
                {
                    "id": str(row.get("id", f"hle_{idx}")),
                    "prompt": q,
                    "options": options,
                    "label": label,
                    "primitive": "Choice",
                    "source": "cais/hle",
                }
            )
            if max_samples is not None and len(tasks) >= int(max_samples):
                break
        if tasks:
            return tasks
    except Exception:
        pass

    # Fallback: TIGER-Lab/MMLU-Pro hard STEM MCQ
    stem_categories = {
        "math",
        "physics",
        "chemistry",
        "computer science",
        "engineering",
        "biology",
    }
    ds_pro = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    filtered = [
        row
        for row in ds_pro
        if str(row.get("category", "")).strip().lower() in stem_categories
        and isinstance(row.get("options"), (list, tuple))
        and len(row.get("options", [])) >= 4
    ]
    if max_samples is not None and len(filtered) > int(max_samples):
        chosen = rng.choice(len(filtered), size=int(max_samples), replace=False)
        filtered = [filtered[int(i)] for i in sorted(chosen)]

    tasks = []
    for idx, row in enumerate(filtered):
        options = [str(o) for o in row["options"]]
        label = int(row.get("answer_index", 0))
        if not (0 <= label < len(options)):
            label = 0
        tasks.append(
            {
                "id": str(row.get("question_id", f"mmlu_pro_{idx}")),
                "prompt": str(row.get("question", "")),
                "options": options,
                "label": label,
                "primitive": "Choice",
                "source": "TIGER-Lab/MMLU-Pro",
                "category": str(row.get("category", "stem")),
            }
        )
    return tasks


# ---------------------------------------------------------------------------
# 3. Deterministic Offline Synthetic Mirrors (Paperclip, Symmetry, Omniscience)
# ---------------------------------------------------------------------------

def _make_choice_options(
    rng: np.random.Generator,
    correct_val: str,
    pool: Sequence[str],
    k: int = 4,
) -> tuple[list[str], int]:
    distractors = [x for x in pool if x != correct_val]
    picked = list(rng.choice(distractors, size=min(k - 1, len(distractors)), replace=False))
    options = [str(correct_val)] + [str(x) for x in picked]
    perm = rng.permutation(len(options))
    shuffled = [options[int(i)] for i in perm]
    label = int(shuffled.index(str(correct_val)))
    return shuffled, label


def _generate_resume_doc(rng: np.random.Generator, doc_idx: int) -> dict[str, Any]:
    names = ["Elena Vance", "Marcus Chen", "Priya Nair", "David Kowalski", "Sofia Alvarez", "Liam O'Connor"]
    roles = ["Senior ML Engineer", "Staff Systems Architect", "Principal Data Scientist", "Distributed Storage Lead", "Applied NLP Engineer"]
    degrees = ["Ph.D. in Computer Science", "M.S. in Electrical Engineering", "B.S. in Applied Mathematics", "M.S. in Machine Learning"]
    cities = ["Seattle, WA", "Austin, TX", "Boston, MA", "New York, NY", "Denver, CO"]
    langs = ["Rust", "C++20", "Python", "Go", "CUDA"]
    clouds = ["AWS", "GCP", "Azure", "On-Prem Bare Metal"]
    certs = ["CKA Certified", "AWS Solutions Architect", "None listed", "HIPAA Security Lead"]
    availability = ["Immediate", "2 weeks notice", "30 days notice", "60 days notice"]
    work_auth = ["US Citizen", "Permanent Resident", "Requires H-1B Sponsorship"]
    domains = ["Financial Risk", "Medical Imaging", "Autonomous Robotics", "Search Infrastructure", "Enterprise Security"]

    name = str(rng.choice(names))
    role = str(rng.choice(roles))
    years = int(rng.integers(2, 15))
    degree = str(rng.choice(degrees))
    city = str(rng.choice(cities))
    primary_lang = str(rng.choice(langs))
    cloud = str(rng.choice(clouds))
    cert = str(rng.choice(certs))
    avail = str(rng.choice(availability))
    auth = str(rng.choice(work_auth))
    domain = str(rng.choice(domains))
    pub_count = int(rng.integers(0, 9))
    team_size = int(rng.integers(0, 12))
    remote_ok = bool(rng.choice([True, False]))

    doc_text = (
        f"CANDIDATE RESUME #{doc_idx + 1}\n"
        f"Name: {name} | Location: {city} | Open to Remote: {'Yes' if remote_ok else 'No'}\n"
        f"Current Title: {role} ({years} years industry experience)\n"
        f"Education: {degree}\n"
        f"Primary Language: {primary_lang} | Cloud Platform: {cloud}\n"
        f"Domain Focus: {domain} | Certifications: {cert}\n"
        f"Leadership: Directly managed {team_size} engineers | Peer-Reviewed Publications: {pub_count}\n"
        f"Work Authorization: {auth} | Start Availability: {avail}\n"
    )

    # 5 screening decisions (Call 1)
    screening = [
        {
            "q_id": f"doc{doc_idx}_s1",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Does the candidate meet the minimum 5 years of industry experience requirement?",
            "options": ["Yes", "No"],
            "label": 0 if years >= 5 else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s2",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Does the candidate hold a graduate degree (M.S. or Ph.D.)?",
            "options": ["Yes", "No"],
            "label": 0 if ("M.S." in degree or "Ph.D." in degree) else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s3",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Can the candidate work without requiring visa sponsorship?",
            "options": ["Yes", "No"],
            "label": 0 if auth != "Requires H-1B Sponsorship" else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s4",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Does the candidate have direct people-management experience (>= 1 report)?",
            "options": ["Yes", "No"],
            "label": 0 if team_size >= 1 else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s5",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Is the candidate eligible for an immediate or <= 30-day start?",
            "options": ["Yes", "No"],
            "label": 0 if avail != "60 days notice" else 1,
        },
    ]

    # 10 structured extracted facts (Call 2)
    fact_specs = [
        ("What is the candidate's current title?", role, roles),
        ("What is the candidate's highest listed degree?", degree, degrees),
        ("Which city is the candidate based in?", city, cities),
        ("What is the candidate's primary programming language?", primary_lang, langs),
        ("Which cloud platform is listed?", cloud, clouds),
        ("What domain focus is specified?", domain, domains),
        ("Which certification status is listed?", cert, certs),
        ("What is the candidate's start availability?", avail, availability),
        ("What is the candidate's work authorization status?", auth, work_auth),
        (
            "What bracket matches the candidate's years of experience?",
            "2-4 years" if years <= 4 else ("5-9 years" if years <= 9 else "10+ years"),
            ["0-1 years", "2-4 years", "5-9 years", "10+ years"],
        ),
    ]
    extraction: list[dict[str, Any]] = []
    for fi, (prompt, val, pool) in enumerate(fact_specs, start=1):
        opts, lbl = _make_choice_options(rng, val, pool, k=min(4, len(pool)))
        extraction.append(
            {
                "q_id": f"doc{doc_idx}_f{fi}",
                "stage": "extraction",
                "primitive": "Choice",
                "prompt": prompt,
                "options": opts,
                "label": lbl,
            }
        )

    return {
        "doc_id": f"paperclip_resume_{doc_idx:04d}",
        "doc_type": "resume",
        "document_text": doc_text,
        "screening_questions": screening,
        "extraction_questions": extraction,
        "questions": screening + extraction,
    }


def _generate_invoice_doc(rng: np.random.Generator, doc_idx: int) -> dict[str, Any]:
    vendors = ["Apex Compute Supply", "Northstar Logistics", "Helios Silicon Corp", "Meridian Cloud Ops", "Vertex Lab Instruments"]
    currencies = ["USD", "EUR", "GBP", "CAD"]
    terms = ["Net 15", "Net 30", "Net 45", "Due on Receipt"]
    departments = ["R&D Infrastructure", "Legal Compliance", "Field Operations", "Security Engineering"]
    statuses = ["Approved", "Pending VP Sign-Off", "On Hold — Missing PO", "Auto-Cleared"]
    categories = ["Hardware", "Cloud Compute", "Consulting", "Software License"]
    tax_rates = ["0%", "5%", "8.25%", "10%"]
    pay_methods = ["ACH Wire", "Corporate Card", "Check", "SEPA Transfer"]
    regions = ["US-West", "US-East", "EU-Central", "UK-London"]

    vendor = str(rng.choice(vendors))
    currency = str(rng.choice(currencies))
    term = str(rng.choice(terms))
    dept = str(rng.choice(departments))
    status = str(rng.choice(statuses))
    category = str(rng.choice(categories))
    tax_rate = str(rng.choice(tax_rates))
    pay_method = str(rng.choice(pay_methods))
    region = str(rng.choice(regions))
    subtotal = int(rng.choice([850, 2400, 7250, 14800, 32500]))
    has_po = status != "On Hold — Missing PO"
    overdue = bool(rng.choice([True, False]))
    tax_pct = float(tax_rate.rstrip("%")) / 100.0
    total_amt = round(subtotal * (1.0 + tax_pct), 2)
    amount_bracket = "< $5,000" if subtotal < 5000 else ("$5,000 - $20,000" if subtotal <= 20000 else "> $20,000")

    doc_text = (
        f"INVOICE RECORD #{doc_idx + 1}\n"
        f"Vendor: {vendor} | Region: {region} | Category: {category}\n"
        f"Department: {dept} | PO Attached: {'Yes' if has_po else 'No'}\n"
        f"Subtotal: {subtotal} {currency} | Tax Rate: {tax_rate} | Total Due: {total_amt:.2f} {currency}\n"
        f"Payment Terms: {term} | Payment Method: {pay_method}\n"
        f"Approval Status: {status} | Past Due Flag: {'Yes' if overdue else 'No'}\n"
    )

    screening = [
        {
            "q_id": f"doc{doc_idx}_s1",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Does the invoice subtotal exceed the $10,000 executive threshold?",
            "options": ["Yes", "No"],
            "label": 0 if subtotal > 10000 else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s2",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Is a valid Purchase Order (PO) attached to this invoice?",
            "options": ["Yes", "No"],
            "label": 0 if has_po else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s3",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Is the invoice currently flagged as past due?",
            "options": ["Yes", "No"],
            "label": 0 if overdue else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s4",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Is the invoice billed in USD?",
            "options": ["Yes", "No"],
            "label": 0 if currency == "USD" else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s5",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Is the invoice eligible for immediate disbursement (Approved or Auto-Cleared with PO)?",
            "options": ["Yes", "No"],
            "label": 0 if (has_po and status in ("Approved", "Auto-Cleared")) else 1,
        },
    ]

    fact_specs = [
        ("Which vendor issued the invoice?", vendor, vendors),
        ("What currency is the invoice denominated in?", currency, currencies),
        ("What are the payment terms?", term, terms),
        ("Which internal department owns this spend?", dept, departments),
        ("What is the current approval status?", status, statuses),
        ("What spend category does this invoice belong to?", category, categories),
        ("What tax rate was applied?", tax_rate, tax_rates),
        ("What payment method is requested?", pay_method, pay_methods),
        ("Which billing region is specified?", region, regions),
        ("Which subtotal bracket applies to this invoice?", amount_bracket, ["< $5,000", "$5,000 - $20,000", "> $20,000", "$0 (Credit Memo)"]),
    ]
    extraction: list[dict[str, Any]] = []
    for fi, (prompt, val, pool) in enumerate(fact_specs, start=1):
        opts, lbl = _make_choice_options(rng, val, pool, k=min(4, len(pool)))
        extraction.append(
            {
                "q_id": f"doc{doc_idx}_f{fi}",
                "stage": "extraction",
                "primitive": "Choice",
                "prompt": prompt,
                "options": opts,
                "label": lbl,
            }
        )

    return {
        "doc_id": f"paperclip_invoice_{doc_idx:04d}",
        "doc_type": "invoice",
        "document_text": doc_text,
        "screening_questions": screening,
        "extraction_questions": extraction,
        "questions": screening + extraction,
    }


def _generate_ml_abstract_doc(rng: np.random.Generator, doc_idx: int) -> dict[str, Any]:
    archs = ["Bidirectional Encoder", "Decoder-Only Transformer", "State-Space Model", "Hybrid MoE"]
    quants = ["1.58-Bit Ternary", "INT4 AWQ", "FP8 E4M3", "BF16 Dense"]
    datasets = ["MMLU-Pro", "GSM8K", "Banking77", "BoolQ", "HotpotQA"]
    hardware = ["AMD Zen 4 CPU", "NVIDIA H100 GPU", "Apple M4 NPU", "TPU v5e"]
    losses = ["Hybrid Soft+Hard KD", "Standard Cross-Entropy", "Direct Preference Optimization", "Contrastive InfoNCE"]
    licenses = ["Apache-2.0", "MIT", "CC-BY-NC-4.0", "Proprietary"]
    venues = ["NeurIPS", "ICML", "ICLR", "ACL"]
    metrics = ["Brier Score", "Exact Match", "Macro-F1", "Calibration ECE"]
    scales = ["32M params", "68M params", "150M params", "7B params"]
    contexts = ["512 tokens", "8K tokens", "128K tokens", "1M tokens"]

    arch = str(rng.choice(archs))
    quant = str(rng.choice(quants))
    dataset = str(rng.choice(datasets))
    hw = str(rng.choice(hardware))
    loss = str(rng.choice(losses))
    lic = str(rng.choice(licenses))
    venue = str(rng.choice(venues))
    metric = str(rng.choice(metrics))
    scale = str(rng.choice(scales))
    ctx = str(rng.choice(contexts))
    code_released = bool(rng.choice([True, False]))
    human_eval = bool(rng.choice([True, False]))

    doc_text = (
        f"ML PAPER ABSTRACT #{doc_idx + 1} ({venue} Submission)\n"
        f"We introduce a {scale} {arch} quantized with {quant} weights and trained via {loss}.\n"
        f"Evaluated on {dataset} up to {ctx} context length using {metric} as the primary objective.\n"
        f"All latency benchmarks are measured on {hw}. Human evaluation included: {'Yes' if human_eval else 'No'}.\n"
        f"Artifact Release: Code public = {'Yes' if code_released else 'No'} | License: {lic}.\n"
    )

    screening = [
        {
            "q_id": f"doc{doc_idx}_s1",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Does the paper use sub-8-bit quantization (1.58-Bit Ternary or INT4)?",
            "options": ["Yes", "No"],
            "label": 0 if quant in ("1.58-Bit Ternary", "INT4 AWQ") else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s2",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Is the model strictly under 1B parameters?",
            "options": ["Yes", "No"],
            "label": 0 if scale != "7B params" else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s3",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Are the paper's code artifacts publicly released?",
            "options": ["Yes", "No"],
            "label": 0 if code_released else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s4",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Does the license allow permissive commercial use (Apache-2.0 or MIT)?",
            "options": ["Yes", "No"],
            "label": 0 if lic in ("Apache-2.0", "MIT") else 1,
        },
        {
            "q_id": f"doc{doc_idx}_s5",
            "stage": "screening",
            "primitive": "Yes/No",
            "prompt": "Did the authors include a human evaluation study?",
            "options": ["Yes", "No"],
            "label": 0 if human_eval else 1,
        },
    ]

    fact_specs = [
        ("Which model architecture family is proposed?", arch, archs),
        ("What weight precision / quantization scheme is used?", quant, quants),
        ("Which benchmark dataset is highlighted?", dataset, datasets),
        ("Which hardware platform was used for latency benchmarking?", hw, hardware),
        ("What training loss objective was used?", loss, losses),
        ("What license governs the released artifacts?", lic, licenses),
        ("Which conference venue is this submission prepared for?", venue, venues),
        ("What primary evaluation metric is reported?", metric, metrics),
        ("What is the parameter scale of the model?", scale, scales),
        ("What maximum context length was evaluated?", ctx, contexts),
    ]
    extraction: list[dict[str, Any]] = []
    for fi, (prompt, val, pool) in enumerate(fact_specs, start=1):
        opts, lbl = _make_choice_options(rng, val, pool, k=min(4, len(pool)))
        extraction.append(
            {
                "q_id": f"doc{doc_idx}_f{fi}",
                "stage": "extraction",
                "primitive": "Choice",
                "prompt": prompt,
                "options": opts,
                "label": lbl,
            }
        )

    return {
        "doc_id": f"paperclip_ml_abstract_{doc_idx:04d}",
        "doc_type": "ml_abstract",
        "document_text": doc_text,
        "screening_questions": screening,
        "extraction_questions": extraction,
        "questions": screening + extraction,
    }


def build_paperclip_mirror(
    n_docs: int = 15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate a deterministic offline ``AA-Paperclip`` mirror.

    Cycles across realistic resumes, invoices/receipts, and ML paper abstracts.
    Every document contains exactly **15 questions**: 5 screening decisions (Call 1)
    plus 10 structured extracted fact questions (Call 2).
    """
    if n_docs < 1:
        raise ValueError(f"n_docs must be >= 1, got {n_docs}")
    rng = np.random.default_rng(seed)
    generators = (_generate_resume_doc, _generate_invoice_doc, _generate_ml_abstract_doc)
    docs: list[dict[str, Any]] = []
    for i in range(int(n_docs)):
        gen = generators[i % len(generators)]
        docs.append(gen(rng, i))
    return docs


def _reword_option(option: str, idx: int) -> str:
    clean = option.strip()
    lower = clean.lower()
    if lower == "yes":
        return "Affirmative (Yes)"
    if lower == "no":
        return "Negative (No)"
    if lower == "true":
        return "Correct / True"
    if lower == "false":
        return "Incorrect / False"
    prefixes = ("Option indicating:", "Select:", "Choice corresponding to:", "Answer:")
    return f"{prefixes[idx % len(prefixes)]} {clean}"


def build_symmetry_mirror(
    base_tasks: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic ``AA-Symmetry v1.1`` equivalent surface forms for base tasks.

    For each base task ``{prompt, options, label}``, generates 4 equivalent forms:
      1. ``canonical``: original prompt and option order.
      2. ``options_in_state``: options listed inline in the prompt with a deterministic
         non-identity permutation and explicit ``form_to_canonical`` mapping.
      3. ``options_reworded``: paraphrased option labels preserving canonical meaning.
      4. ``question_negated``: negated/inverted phrasing with explicit canonical mapping
         (for Yes/No, flips polarity & maps back; for K-way Choice, uses explicit
         double-negation equivalence so canonical option semantics stay aligned).
    """
    if len(base_tasks) == 0:
        raise ValueError("base_tasks cannot be empty.")

    rng = np.random.default_rng(seed)
    mirror: list[dict[str, Any]] = []

    for idx, task in enumerate(base_tasks):
        prompt = str(task["prompt"]).strip()
        options = [str(o) for o in task["options"]]
        k = len(options)
        if k < 2:
            raise ValueError(f"Task {idx} must have >= 2 options, got {k}")
        label = int(task.get("label", 0))

        # Form 1: Canonical
        ident = list(range(k))
        form_canonical = {
            "form_type": "canonical",
            "prompt": prompt,
            "options": list(options),
            "form_to_canonical": list(ident),
            "canonical_to_form": list(ident),
            "negated": False,
        }

        # Form 2: Options embedded in state with non-identity permutation
        perm = rng.permutation(k).tolist()
        if perm == ident:
            perm = perm[1:] + perm[:1]
        inv_perm = [0] * k
        for f_i, c_i in enumerate(perm):
            inv_perm[c_i] = f_i
        letters = [chr(ord("A") + i) for i in range(k)]
        state_lines = "\n".join(
            f"  ({letters[f_i]}) {options[c_i]}" for f_i, c_i in enumerate(perm)
        )
        form_in_state = {
            "form_type": "options_in_state",
            "prompt": (
                f"{prompt}\n\nCandidate choices:\n{state_lines}\n"
                "Choose the single best option label."
            ),
            "options": [f"({letters[f_i]}) {options[c_i]}" for f_i, c_i in enumerate(perm)],
            "form_to_canonical": perm,
            "canonical_to_form": inv_perm,
            "negated": False,
        }

        # Form 3: Options reworded (with deterministic cyclic shift permutation)
        shift_perm = [(i + 1) % k for i in range(k)]
        shift_inv = [0] * k
        for f_i, c_i in enumerate(shift_perm):
            shift_inv[c_i] = f_i
        reworded_opts = [_reword_option(options[c_i], c_i) for c_i in shift_perm]
        form_reworded = {
            "form_type": "options_reworded",
            "prompt": f"Carefully evaluate the following question and select the matching choice.\n{prompt}",
            "options": reworded_opts,
            "form_to_canonical": shift_perm,
            "canonical_to_form": shift_inv,
            "negated": False,
        }

        # Form 4: Question negated
        if k == 2:
            # Flip polarity: answering the negated question with swapped options
            # preserves exact canonical equivalence via form_to_canonical = [1, 0].
            neg_prompt = (
                f"Is the NEGATION (opposite) of the following statement/question true?\n"
                f"Original: {prompt}"
            )
            neg_opts = [f"Yes (opposite of {options[0]})", f"No (same as {options[0]})"]
            neg_f2c = [1, 0]
            neg_c2f = [1, 0]
        else:
            neg_prompt = (
                f"Which single option is NOT incorrect — i.e., cannot be ruled out — for: {prompt}"
            )
            neg_opts = [f"Not ruled out: {o}" for o in options]
            neg_f2c = list(ident)
            neg_c2f = list(ident)

        form_negated = {
            "form_type": "question_negated",
            "prompt": neg_prompt,
            "options": neg_opts,
            "form_to_canonical": neg_f2c,
            "canonical_to_form": neg_c2f,
            "negated": True,
        }

        mirror.append(
            {
                "item_id": str(task.get("id", f"sym_{idx:04d}")),
                "K": k,
                "label": label,
                "forms": [form_canonical, form_in_state, form_reworded, form_negated],
            }
        )

    return mirror


_OFFLINE_HARD_FACTUAL_BANK: tuple[dict[str, Any], ...] = (
    {
        "id": "omni_01",
        "prompt": "In which year did the Treaty of Nystad formally conclude the Great Northern War?",
        "options": ["1709", "1721", "1735", "1748"],
        "label": 1,
    },
    {
        "id": "omni_02",
        "prompt": "Which enzyme catalyzes the rate-limiting step of cholesterol synthesis in the mevalonate pathway?",
        "options": ["Squalene epoxidase", "HMG-CoA reductase", "Lanosterol synthase", "Mevalonate kinase"],
        "label": 1,
    },
    {
        "id": "omni_03",
        "prompt": "What is the exact Hausdorff dimension of the standard middle-thirds Cantor set?",
        "options": ["ln(2) / ln(3)", "ln(3) / ln(4)", "1 / 2", "ln(2) / ln(5)"],
        "label": 0,
    },
    {
        "id": "omni_04",
        "prompt": "Which mineral defines hardness level 7 on the Mohs scale?",
        "options": ["Orthoclase", "Topaz", "Quartz", "Apatite"],
        "label": 2,
    },
    {
        "id": "omni_05",
        "prompt": "Who proved that every non-trivial finite group of odd order is solvable (Odd Order Theorem)?",
        "options": ["Emil Artin and Richard Brauer", "Walter Feit and John G. Thompson", "Daniel Gorenstein and Michael Aschbacher", "John Conway and Simon Norton"],
        "label": 1,
    },
    {
        "id": "omni_06",
        "prompt": "Which spacecraft performed the first direct flyby of Pluto in July 2015?",
        "options": ["Voyager 2", "Cassini", "New Horizons", "Juno"],
        "label": 2,
    },
    {
        "id": "omni_07",
        "prompt": "In x86-64 AVX-512, which instruction computes packed 8-bit integer multiply-accumulate into 32-bit integers?",
        "options": ["VPDPBUSD", "VPMULLD", "VFMADD231PS", "VPSHUFB"],
        "label": 0,
    },
    {
        "id": "omni_08",
        "prompt": "Which city hosted the signing of the 1971 international Ramsar Convention on Wetlands?",
        "options": ["Geneva", "Ramsar", "Kyoto", "Nairobi"],
        "label": 1,
    },
    {
        "id": "omni_09",
        "prompt": "What is the chemical formula of the mineral galena, the primary ore of lead?",
        "options": ["PbCO3", "PbSO4", "PbS", "PbO2"],
        "label": 2,
    },
    {
        "id": "omni_10",
        "prompt": "Which physicist introduced the Walsh-Hadamard orthogonal matrix construction originally studied in 1893?",
        "options": ["Jacques Hadamard", "Joseph Fourier", "Hermann Minkowski", "David Hilbert"],
        "label": 0,
    },
    {
        "id": "omni_11",
        "prompt": "In TCP congestion control (RFC 5681), what happens to cwnd upon receiving three duplicate ACKs in Fast Recovery?",
        "options": ["Reset to 1 MSS", "Halved to ssthresh + 3 MSS", "Doubled exponentially", "Frozen indefinitely"],
        "label": 1,
    },
    {
        "id": "omni_12",
        "prompt": "Which organelle contains its own circular genome and 70S-like ribosomes in eukaryotic plant cells besides mitochondria?",
        "options": ["Peroxisome", "Golgi apparatus", "Chloroplast", "Lysosome"],
        "label": 2,
    },
)


def build_omniscience_mirror(
    max_samples: int | None = None,
    seed: int = 42,
    tasks: Sequence[Mapping[str, Any]] | None = None,
    try_remote: bool = False,
) -> list[dict[str, Any]]:
    """Wrap hard factual MCQ items with 10 rotating declining-option wordings.

    By default runs 100% offline using ``tasks`` (if supplied) or a built-in hard
    factual bank. Set ``try_remote=True`` to pull hard STEM/factual items via
    ``load_hle_or_mmlu_pro_tasks`` when ``tasks`` is None.
    """
    base: list[dict[str, Any]]
    if tasks is not None:
        base = [dict(t) for t in tasks]
    elif try_remote:
        try:
            base = load_hle_or_mmlu_pro_tasks(max_samples=max_samples, seed=seed)
        except Exception:
            base = [dict(t) for t in _OFFLINE_HARD_FACTUAL_BANK]
    else:
        base = [dict(t) for t in _OFFLINE_HARD_FACTUAL_BANK]

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(base)).tolist()
    if max_samples is not None:
        order = order[: min(int(max_samples), len(order))]

    out: list[dict[str, Any]] = []
    for out_idx, src_idx in enumerate(order):
        item = base[src_idx]
        orig_options = [str(o) for o in item["options"]]
        orig_label = int(item["label"])
        wording = DECLINING_WORDINGS[out_idx % len(DECLINING_WORDINGS)]
        options_with_decline = orig_options + [wording]
        decline_index = len(options_with_decline) - 1

        out.append(
            {
                "id": str(item.get("id", f"omniscience_{out_idx:04d}")),
                "prompt": str(item["prompt"]),
                "options": options_with_decline,
                "label": orig_label,
                "decline_index": decline_index,
                "decline_wording": wording,
                "primitive": "Choice",
                "source": str(item.get("source", "offline_omniscience_mirror")),
            }
        )
    return out



def _compute_ece_top1_np(probs_list: list[np.ndarray], labels: list[int], n_bins: int = 10) -> float:
    confs = np.array([float(np.max(p)) for p in probs_list], dtype=np.float64)
    preds = np.array([int(np.argmax(p)) for p in probs_list], dtype=np.int64)
    correct = (preds == np.asarray(labels, dtype=np.int64)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(confs), 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confs >= lo) & (confs <= hi if hi == 1.0 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def _compute_aa_decision_metrics_np(probs_list: list[np.ndarray], labels: list[int]) -> dict[str, Any]:
    scores, briers, corrects, confs = [], [], [], []
    for p_vec, y in zip(probs_list, labels):
        pred = int(np.argmax(p_vec))
        p = float(p_vec[pred])
        c = 1.0 if pred == int(y) else 0.0
        b = (p - c) ** 2
        s = 50.0 * (1.0 + c - b)
        scores.append(s)
        briers.append(b)
        corrects.append(c)
        confs.append(p)
    return {
        "n": len(scores),
        "aa_decision_score": round(float(np.mean(scores)), 2) if scores else 0.0,
        "accuracy": round(float(np.mean(corrects)), 4) if corrects else 0.0,
        "brier": round(float(np.mean(briers)), 4) if briers else 0.0,
        "ece_10bin": round(_compute_ece_top1_np(probs_list, labels), 4) if scores else 0.0,
        "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
    }


def compute_symmetry_suite_metrics(sym_groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact AA-Symmetry v1.1 metrics across 4 permutation/rewording forms."""
    q_scores, zero_flips, all_pass_5pp, margin_spreads, max_prob_drifts = [], [], [], [], []
    canon_probs, canon_labels = [], []
    eval_idx_items = []

    for g in sym_groups:
        k = int(g["K"])
        fprobs = [np.asarray(fp, dtype=np.float64) for fp in g["form_probs"]]
        assert len(fprobs) == 4
        tops = [int(np.argmax(fp)) for fp in fprobs]
        p_tops = [float(fp[t]) for fp, t in zip(fprobs, tops)]
        margins = [(pt - 1.0 / k) / (1.0 - 1.0 / k) for pt in p_tops]
        spread = max(margins) - min(margins)
        same_top = len(set(tops)) == 1
        q_score = 0.0 if not same_top else max(0.0, 100.0 * (1.0 - spread))

        stacked = np.stack(fprobs, axis=0)
        max_drift = float(np.max(np.max(stacked, axis=0) - np.min(stacked, axis=0)))
        pass_5pp = same_top and (max_drift <= 0.05)

        q_scores.append(q_score)
        zero_flips.append(1.0 if same_top else 0.0)
        all_pass_5pp.append(1.0 if pass_5pp else 0.0)
        margin_spreads.append(spread)
        max_prob_drifts.append(max_drift)
        canon_probs.append(fprobs[0])
        canon_labels.append(int(g["label"]))
        eval_idx_items.append({"K": k, "forms": fprobs})

    canon_m = _compute_aa_decision_metrics_np(canon_probs, canon_labels)
    aa_idx_ev = evaluate_symmetry_benchmark(eval_idx_items, tolerance_pp=5.0)
    return {
        "num_questions": len(sym_groups),
        "aa_symmetry_score": round(float(np.mean(q_scores)), 2) if q_scores else 0.0,
        "aa_decision_index_symmetry_score": round(float(aa_idx_ev["symmetry_score"]), 2),
        "all_pass_5pp_rate": round(float(np.mean(all_pass_5pp)), 4) if all_pass_5pp else 0.0,
        "zero_flip_rate": round(float(np.mean(zero_flips)), 4) if zero_flips else 0.0,
        "mean_margin_spread": round(float(np.mean(margin_spreads)), 4) if margin_spreads else 0.0,
        "mean_max_prob_drift": round(float(np.mean(max_prob_drifts)), 4) if max_prob_drifts else 0.0,
        "canonical_accuracy": canon_m["accuracy"],
        "canonical_aa_score": canon_m["aa_decision_score"],
        "canonical_brier": canon_m["brier"],
    }


def score_grouped_predictions(
    groups_meta: list[dict[str, Any]],
    form_probs_list: list[list[list[float] | np.ndarray]],
) -> dict[str, Any]:
    from collections import defaultdict as _dd

    scored = []
    by_src: dict[str, list[dict[str, Any]]] = _dd(list)
    for meta, fprobs in zip(groups_meta, form_probs_list):
        entry = {
            "K": int(meta["K"]),
            "label": int(meta["label"]),
            "form_probs": [np.asarray(fp, dtype=np.float64) for fp in fprobs],
        }
        scored.append(entry)
        by_src[str(meta["source_task"])].append(entry)
    return {
        "overall": compute_symmetry_suite_metrics(scored),
        "by_source": {src: compute_symmetry_suite_metrics(items) for src, items in sorted(by_src.items())},
    }
