"""Standalone dataset split loader for wes-benchmarks (zero internal dependencies).

Loads the exact bit-identical `seed=42` held-out evaluation splits (4,084 decisions
across 6 AA Decision Index v2.1 methodology suites + 150 unseen Stanford ContractNLI
NDAs). If the local cache file is not present, downloads and SHA-256-verifies the
public GitHub Release asset (`v1.0-splits`) automatically.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any, Sequence

RELEASE_BASE_URL = "https://github.com/jordan-gibbs/wes-benchmarks/releases/download/v1.0-splits"
DATASETS_CACHE_GZ_URL = f"{RELEASE_BASE_URL}/datasets_cache.json.gz"
CONTRACTNLI_JSON_URL = f"{RELEASE_BASE_URL}/contractnli_test_50pc_seed42.json"
EXPECTED_DATASETS_SHA256 = "0e69450931e266c9fbab863e3e9c58811f5283f1449eb22d7ec6f8e7cd39dce6"


def _download_bytes(url: str, timeout_s: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "wes-benchmarks/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def ensure_datasets_cache(
    cache_path: Path,
    required_suites: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load `datasets_cache.json`, downloading from GitHub Release `v1.0-splits` if absent."""
    if not cache_path.is_file():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[DATASET] Downloading bit-identical seed=42 splits from {DATASETS_CACHE_GZ_URL} ...")
        gz_bytes = _download_bytes(DATASETS_CACHE_GZ_URL)
        raw_bytes = gzip.decompress(gz_bytes)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != EXPECTED_DATASETS_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch for downloaded datasets_cache.json: "
                f"got {actual_sha}, expected {EXPECTED_DATASETS_SHA256}"
            )
        cache_path.write_bytes(raw_bytes)
        print(f"[DATASET] Verified SHA-256 ({actual_sha[:16]}) and cached to {cache_path}")

    data = json.loads(cache_path.read_text(encoding="utf-8"))
    if required_suites:
        for s in required_suites:
            if s != "contractnli" and s not in data:
                raise KeyError(f"Required suite {s!r} missing from {cache_path}")
    return data


def ensure_contractnli_split(out_dir: Path, n_per_class: int = 50, seed: int = 42) -> list[dict[str, Any]]:
    """Load the exact 150-NDA ContractNLI split (50/class, seed=42)."""
    local_cache = out_dir / f"contractnli_test_{n_per_class}pc_seed{seed}.json"
    if local_cache.is_file():
        return json.loads(local_cache.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    if n_per_class == 50 and seed == 42:
        try:
            print(f"[DATASET] Downloading ContractNLI split from {CONTRACTNLI_JSON_URL} ...")
            raw_bytes = _download_bytes(CONTRACTNLI_JSON_URL)
            items = json.loads(raw_bytes.decode("utf-8"))
            local_cache.write_bytes(raw_bytes)
            return items
        except Exception as exc:
            print(f"[DATASET] Release fetch unavailable ({exc}); building directly from Hugging Face...")

    import random
    from datasets import load_dataset

    label_map = {"entailment": 0, "contradiction": 1, "neutral": 2}
    ds = load_dataset(
        "parquet",
        data_files={
            "test": "https://huggingface.co/datasets/presencesw/contractnli/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
        },
        split="test",
    )
    by_lbl: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for i, r in enumerate(ds):
        gl = str(r.get("gold_label") or "").strip().lower()
        if gl not in label_map:
            continue
        lbl = label_map[gl]
        by_lbl[lbl].append(
            {
                "id": f"cnli_{i:04d}",
                "contract": str(r["sentence1"]).strip(),
                "clause": str(r["sentence2"]).strip(),
                "label": lbl,
                "gold_label": gl,
            }
        )
    rng = random.Random(seed)
    items = []
    for lbl in (0, 1, 2):
        pool = by_lbl[lbl]
        rng.shuffle(pool)
        items.extend(pool[:n_per_class])
    rng.shuffle(items)
    local_cache.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items
