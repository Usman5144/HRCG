#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hrcg_clean_method_audit_frontier_auto_v2_matched768.py

Clean/fair methodology audit for HRCG and HRCG-S, with an optional 768-token matched-length check.

This submission version defaults to the final Reddit/XSum seven-generator scope.
Pass --datasets auto --generators auto only for exploratory directory-wide scans.

Why this script exists
----------------------
This is NOT another exploratory result-mining script. It is a paper-audit script
that checks whether the HRCG/HRCG-S methodology is mathematically and empirically clean:

1) Does the proposed raw order-gap statistic A24 separate human and AI text?
2) Is the signed LC score or the absolute LC anomaly score more justified?
3) Is the 2-gram/4-gram choice better than simple H2/H4-only alternatives?
4) Does length-conditioned calibration reduce length dependence?
5) Are calibration/evaluation overlaps detectable from available hashes/text?
6) Are all metrics computed with one transparent score orientation?

Main fixed method under audit
-----------------------------
H_m(x)    = - KenLM_m.score(x, bos=True, eos=True) / whitespace_word_count(x)
HRCG(x)   = A24(x) = (H2(x) - H4(x)) / (H2(x) + eps)
HRCG-S(x) = (A24(x) - local_human_median_A24(|x|)) /
            local_human_scale_A24(|x|)

Final paper configuration
-------------------------
The calibration parameters were selected on the separate Writing development
domain and then fixed for Reddit and XSum:

    relative length-window width rho = 0.25
    fallback neighbor count      k   = 100

The script also computes diagnostic alternatives, but it marks them clearly as
ablations/diagnostics, not as post-hoc replacements.

Expected raw input format
-------------------------
1) HPD/DetectGPT style JSON:
   {"original": [human texts...], "sampled": [AI texts...]}

2) JSONL/list-of-dicts with text + label fields:
   {"text": "...", "label": "human"} or {"text": "...", "label": 0/1}

Output files
------------
<out_dir>/gramguard_audit_all_scores.csv
<out_dir>/gramguard_audit_condition_metrics.csv
<out_dir>/gramguard_audit_overall_metrics.csv
<out_dir>/gramguard_audit_dataset_metrics.csv
<out_dir>/gramguard_audit_generator_metrics.csv
<out_dir>/gramguard_audit_direction_shift.csv
<out_dir>/gramguard_audit_length_dependence.csv
<out_dir>/gramguard_audit_calibration_coverage.csv
<out_dir>/gramguard_audit_leakage.txt
<out_dir>/gramguard_audit_recommendation.txt
<out_dir>/gramguard_audit_tables.tex

Example
-------
python3 hrcg_clean_method_audit_frontier_auto.py \
  --raw_dir datasets_main_frontier_clean_27 \
  --out_dir outputs_hpd/gramguard_clean_method_audit_frontier27 \
  --kenlm_2 /path/to/local/kenlm_human_ref/models/binary/umbc_2gram.binary \
  --kenlm_4 /path/to/local/kenlm_human_ref/models/binary/umbc_4gram.trie.binary \
  --kenlm_3 /path/to/local/kenlm_human_ref/models/binary/umbc_3gram.binary \
  --calibration_csv outputs_hpd/anscore_zs_human_null/umbc_human_null_antique_features_10000.csv \
  --datasets auto \
  --generators auto \
  --rel_length_window 0.25 \
  --min_neighbors 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from transformers import AutoTokenizer
except Exception as e:  # pragma: no cover
    AutoTokenizer = None
    TRANSFORMERS_IMPORT_ERROR = e
else:
    TRANSFORMERS_IMPORT_ERROR = None

try:
    import kenlm
except Exception as e:  # pragma: no cover
    kenlm = None
    KENLM_IMPORT_ERROR = e
else:
    KENLM_IMPORT_ERROR = None

EPS = 1e-12

DEFAULT_DATASETS = ["reddit", "xsum"]
DEFAULT_GENERATORS = [
    "claude-3-haiku",
    "deepseek-v3",
    "gemini-2.5-pro",
    "gpt-3.5-turbo",
    "gpt-4",
    "gpt-4-turbo",
    "qwen3-235b-a22b",
]

# Final HRCG-S configuration selected on the separate Writing development domain.
FINAL_REL_LENGTH_WINDOW = 0.25
FINAL_MIN_NEIGHBORS = 100

# -----------------------------------------------------------------------------
# Basic text/data utilities
# -----------------------------------------------------------------------------

def clean_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    s = str(x).replace("\u0000", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", s).strip()


def word_count(text: Any) -> int:
    s = clean_text(text)
    return len(s.split()) if s else 0


def text_hash(text: Any) -> str:
    return hashlib.md5(clean_text(text).encode("utf-8", errors="ignore")).hexdigest()


def canonical_generator_key(value: Any) -> str:
    """Normalize punctuation/case for robust generator alias matching."""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def normalize_generator(g: str) -> str:
    """Map stored filename aliases to the paper-facing generator names."""
    raw = str(g).strip()
    key = canonical_generator_key(raw)

    aliases = {
        "claude3haiku": "claude-3-haiku",
        "deepseekv3": "deepseek-v3",
        "gemini25pro": "gemini-2.5-pro",
        "gemini": "gemini",
        "gpt35turbo": "gpt-3.5-turbo",
        "turbo35": "gpt-3.5-turbo",
        "turbo3p5": "gpt-3.5-turbo",
        "gpt4": "gpt-4",
        "gpt4o": "gpt-4o",
        "gpt4turbo": "gpt-4-turbo",
        "kimik2": "kimi-k2",
        "qwen3235ba22b": "qwen3-235b-a22b",
        "gpt51": "gpt-5.1",
    }

    return aliases.get(key, raw.lower())


def generator_file_tokens(g: str) -> List[str]:
    """Return all known filename tokens for a paper-facing generator name."""
    normalized = normalize_generator(g)

    token_map = {
        "claude-3-haiku": [
            "claude-3-haiku",
            "claude3haiku",
            "claude_3_haiku",
        ],
        "deepseek-v3": [
            "deepseek-v3",
            "deepseekv3",
            "deepseek_v3",
        ],
        "gemini-2.5-pro": [
            "gemini-2.5-pro",
            "gemini2.5pro",
            "gemini25pro",
            "gemini_2.5_pro",
        ],
        "gpt-3.5-turbo": [
            "gpt-3.5-turbo",
            "gpt35turbo",
            "turbo_3.5",
            "turbo_3p5",
            "turbo-3.5",
            "gpt-3.5",
        ],
        "gpt-4": [
            "gpt-4",
            "gpt4",
        ],
        "gpt-4o": [
            "gpt-4o",
            "gpt4o",
            "gpt_4o",
        ],
        "gpt-4-turbo": [
            "gpt-4-turbo",
            "gpt4turbo",
            "gpt_4_turbo",
        ],
        "kimi-k2": [
            "kimi-k2",
            "kimik2",
            "kimi_k2",
        ],
        "qwen3-235b-a22b": [
            "qwen3-235b-a22b",
            "qwen3235ba22b",
            "qwen3_235b_a22b",
        ],
        "gpt-5.1": [
            "gpt-5.1",
            "gpt5.1",
            "gpt51",
            "gpt_5.1",
        ],
    }

    return token_map.get(normalized, [normalized])


def parse_raw_filename(path: Path) -> Tuple[str, str]:
    name = path.name
    if not name.endswith(".raw_data.json"):
        raise ValueError(f"Not a raw_data file: {path}")
    stem = name.replace(".raw_data.json", "")
    if "_" not in stem:
        raise ValueError(f"Cannot parse dataset/generator from filename: {path}")
    dataset, generator = stem.split("_", 1)
    return dataset.strip().lower(), normalize_generator(generator.strip())


def find_raw_file(raw_dir: Path, dataset: str, generator: str) -> Optional[Path]:
    for token in generator_file_tokens(generator):
        p = raw_dir / f"{dataset}_{token}.raw_data.json"
        if p.exists():
            return p
    return None


def normalize_label(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"0", "human", "real", "original", "reference", "gold"}:
            return 0
        if s in {"1", "ai", "machine", "generated", "sampled", "model", "llm"}:
            return 1
        return None
    try:
        v = int(x)
        if v in {0, 1}:
            return v
    except Exception:
        return None
    return None


def load_any_json(path: Path) -> Any:
    txt = path.read_text(encoding="utf-8", errors="replace")
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        rows = []
        for line in txt.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows


def load_raw_data(path: Path, dataset: str, generator: str) -> pd.DataFrame:
    obj = load_any_json(path)
    rows: List[Dict[str, Any]] = []

    # HPD/DetectGPT style.
    if isinstance(obj, dict) and isinstance(obj.get("original"), list) and isinstance(obj.get("sampled"), list):
        for i, text in enumerate(obj["original"]):
            s = clean_text(text)
            if s:
                rows.append({
                    "dataset": dataset,
                    "generator": generator,
                    "sample_id": i,
                    "label": 0,
                    "source_text": s,
                    "raw_file": path.name,
                })
        offset = len(rows)
        for j, text in enumerate(obj["sampled"]):
            s = clean_text(text)
            if s:
                rows.append({
                    "dataset": dataset,
                    "generator": generator,
                    "sample_id": offset + j,
                    "label": 1,
                    "source_text": s,
                    "raw_file": path.name,
                })
        return pd.DataFrame(rows)

    # List of labelled records.
    if isinstance(obj, list):
        for i, r in enumerate(obj):
            if not isinstance(r, dict):
                continue
            lab = None
            for lk in ["label", "labels", "target", "class", "source"]:
                if lk in r:
                    lab = normalize_label(r.get(lk))
                    if lab is not None:
                        break
            text = ""
            for tk in ["text", "source_text", "completion", "response", "content", "original", "sampled", "human", "ai"]:
                if tk in r and isinstance(r.get(tk), str):
                    text = clean_text(r.get(tk))
                    if text:
                        break
            if lab is None or not text:
                continue
            rows.append({
                "dataset": dataset,
                "generator": generator,
                "sample_id": i,
                "label": int(lab),
                "source_text": text,
                "raw_file": path.name,
            })
        return pd.DataFrame(rows)

    raise ValueError(f"Unsupported raw_data format: {path}")


def balanced_limit(df: pd.DataFrame, total_rows: int, seed: int) -> pd.DataFrame:
    if total_rows is None or int(total_rows) <= 0:
        return df.reset_index(drop=True)
    rng = int(seed)
    per_class = max(1, int(total_rows) // 2)
    parts = []
    for label in [0, 1]:
        sub = df[df["label"].astype(int) == label]
        n = min(per_class, len(sub))
        if n > 0:
            parts.append(sub.sample(n=n, random_state=rng, replace=False))
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)

# -----------------------------------------------------------------------------
# Optional GPT-Neo matched-length preprocessing
# -----------------------------------------------------------------------------

def load_length_match_tokenizer(path: str, allow_download: bool = False):
    """Load only the tokenizer used by the neural baseline; no neural model is loaded."""
    if not path:
        return None
    if AutoTokenizer is None:
        raise RuntimeError(
            "Could not import transformers. Install/load transformers first. "
            f"Original import error: {TRANSFORMERS_IMPORT_ERROR}"
        )
    return AutoTokenizer.from_pretrained(
        path,
        use_fast=True,
        local_files_only=not bool(allow_download),
    )


def truncate_to_model_tokens(
    text: Any,
    tokenizer,
    max_model_tokens: int,
) -> Tuple[str, int, int, bool]:
    """
    Truncate a candidate to the first max_model_tokens GPT-Neo tokenizer tokens,
    then decode those complete tokens back to text for KenLM scoring.

    GPT-Neo/GPT-2 tokenizers do not insert BOS/EOS tokens in ordinary encoding,
    so add_special_tokens=False matches the candidate-token cap used for scoring.
    """
    s = clean_text(text)
    if not s or tokenizer is None or int(max_model_tokens) <= 0:
        return s, 0, 0, False

    token_ids = tokenizer.encode(s, add_special_tokens=False)
    original_tokens = int(len(token_ids))
    used_ids = token_ids[: int(max_model_tokens)]
    used_tokens = int(len(used_ids))
    was_truncated = original_tokens > int(max_model_tokens)

    if was_truncated:
        scored_text = tokenizer.decode(
            used_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        scored_text = clean_text(scored_text)
    else:
        # Preserve the original text exactly when it is already within the cap.
        scored_text = s

    return scored_text, original_tokens, used_tokens, was_truncated


def apply_model_token_cap(
    df: pd.DataFrame,
    tokenizer,
    max_model_tokens: int,
) -> pd.DataFrame:
    """Create scoring_text and auditable token/word-length columns."""
    d = df.copy()
    original_texts = d["source_text"].fillna("").astype(str).tolist()

    if tokenizer is None or int(max_model_tokens) <= 0:
        d["scoring_text"] = [clean_text(x) for x in original_texts]
        d["original_model_tokens"] = np.nan
        d["used_model_tokens"] = np.nan
        d["was_truncated_768"] = False
    else:
        rows = [
            truncate_to_model_tokens(x, tokenizer, int(max_model_tokens))
            for x in original_texts
        ]
        d["scoring_text"] = [r[0] for r in rows]
        d["original_model_tokens"] = [r[1] for r in rows]
        d["used_model_tokens"] = [r[2] for r in rows]
        d["was_truncated_768"] = [r[3] for r in rows]

    d["original_word_length"] = [word_count(x) for x in original_texts]
    d["scored_word_length"] = d["scoring_text"].map(word_count)
    return d


def truncation_summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize how often the candidate cap actually changed the benchmark."""
    if "was_truncated_768" not in scores.columns:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    group_specs = [
        ("overall", []),
        ("dataset", ["dataset"]),
        ("dataset_label", ["dataset", "label"]),
        ("condition", ["dataset", "generator"]),
        ("condition_label", ["dataset", "generator", "label"]),
    ]

    for level, group_cols in group_specs:
        groups = [((), scores)] if not group_cols else scores.groupby(group_cols, dropna=False, sort=True)
        for key, g in groups:
            if not isinstance(key, tuple):
                key = (key,)
            row: Dict[str, Any] = {"level": level}
            for col, value in zip(group_cols, key):
                row[col] = value
            flags = g["was_truncated_768"].fillna(False).astype(bool)
            row.update({
                "rows": int(len(g)),
                "truncated_rows": int(flags.sum()),
                "truncated_fraction": float(flags.mean()) if len(g) else np.nan,
                "max_original_model_tokens": float(pd.to_numeric(g.get("original_model_tokens"), errors="coerce").max()),
                "mean_original_model_tokens": float(pd.to_numeric(g.get("original_model_tokens"), errors="coerce").mean()),
                "mean_original_words": float(pd.to_numeric(g.get("original_word_length"), errors="coerce").mean()),
                "mean_scored_words": float(pd.to_numeric(g.get("scored_word_length"), errors="coerce").mean()),
            })
            rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# KenLM scoring and feature construction
# -----------------------------------------------------------------------------

def load_kenlm_model(path: Optional[str]):
    if not path:
        return None
    if kenlm is None:
        raise RuntimeError(
            "Could not import kenlm. Install/load kenlm first. "
            f"Original import error: {KENLM_IMPORT_ERROR}"
        )
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"KenLM model not found: {p}")
    return kenlm.Model(str(p))


def kenlm_H(model, text: str, cache: Dict[str, float]) -> float:
    s = clean_text(text)
    if not s or model is None:
        return float("nan")
    h = text_hash(s)
    if h in cache:
        return cache[h]
    try:
        wc = max(1, word_count(s))
        val = -float(model.score(s, bos=True, eos=True)) / wc
    except Exception:
        val = float("nan")
    cache[h] = val
    return val


def safe_ratio_gap(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    """Normalized cross-order context gain: (lower_order - higher_order) / lower_order."""
    ha = np.asarray(ha, dtype=float)
    hb = np.asarray(hb, dtype=float)
    return (ha - hb) / (np.maximum(ha, EPS))


def compute_features_for_texts(texts: Sequence[str], models: Dict[int, Any], caches: Dict[int, Dict[str, float]]) -> pd.DataFrame:
    out = pd.DataFrame({
        "length": [word_count(t) for t in texts],
        "text_hash": [text_hash(t) for t in texts],
    })
    for n in [2, 3, 4]:
        if models.get(n) is not None:
            out[f"H{n}"] = [kenlm_H(models[n], t, caches[n]) for t in texts]
        else:
            out[f"H{n}"] = np.nan

    # Direct human-reference likelihood/surprisal diagnostics.
    for n in [2, 3, 4]:
        out[f"NegH{n}"] = -pd.to_numeric(out[f"H{n}"], errors="coerce")

    # Raw gains. Main method is A24.
    out["G24"] = pd.to_numeric(out["H2"], errors="coerce") - pd.to_numeric(out["H4"], errors="coerce")
    out["A24"] = safe_ratio_gap(out["H2"].to_numpy(), out["H4"].to_numpy())
    if np.isfinite(pd.to_numeric(out["H3"], errors="coerce")).any():
        out["G23"] = pd.to_numeric(out["H2"], errors="coerce") - pd.to_numeric(out["H3"], errors="coerce")
        out["G34"] = pd.to_numeric(out["H3"], errors="coerce") - pd.to_numeric(out["H4"], errors="coerce")
        out["A23"] = safe_ratio_gap(out["H2"].to_numpy(), out["H3"].to_numpy())
        out["A34"] = safe_ratio_gap(out["H3"].to_numpy(), out["H4"].to_numpy())
    else:
        for c in ["G23", "G34", "A23", "A34"]:
            out[c] = np.nan
    return out

# -----------------------------------------------------------------------------
# Calibration handling
# -----------------------------------------------------------------------------

def detect_col(df: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    lower = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def normalize_calibration_df(df: pd.DataFrame, models: Dict[int, Any], caches: Dict[int, Dict[str, float]], max_rows: int = 0) -> pd.DataFrame:
    d = df.copy()
    if max_rows and max_rows > 0:
        d = d.head(int(max_rows)).copy()

    out = pd.DataFrame()
    length_col = detect_col(d, ["length", "num_words", "word_count", "n_words", "tokens", "num_tokens"])
    text_col = detect_col(d, ["text", "source_text", "original", "sampled", "human"])
    hash_col = detect_col(d, ["text_hash", "source_text_hash", "hash", "md5"])

    if length_col is not None:
        out["length"] = pd.to_numeric(d[length_col], errors="coerce")
    elif text_col is not None:
        out["length"] = d[text_col].map(word_count)
    else:
        raise ValueError("Calibration CSV must contain a length/word_count column or a text column.")

    if hash_col is not None:
        out["text_hash"] = d[hash_col].astype(str)
    elif text_col is not None:
        out["text_hash"] = d[text_col].map(text_hash)
    else:
        out["text_hash"] = ""

    # Load H columns if they exist. Compute from text if needed and possible.
    for n in [2, 3, 4]:
        hcol = detect_col(d, [f"H{n}", f"h{n}", f"H{n}_source", f"source_H{n}"])
        if hcol is not None:
            out[f"H{n}"] = pd.to_numeric(d[hcol], errors="coerce")
        elif text_col is not None and models.get(n) is not None:
            out[f"H{n}"] = [kenlm_H(models[n], t, caches[n]) for t in d[text_col].fillna("").astype(str).tolist()]
        else:
            out[f"H{n}"] = np.nan

    a_col = detect_col(d, ["A24", "Source_A", "source_A", "A", "Global_HighRelG24", "rel_g24", "HighRelG24"])
    if a_col is not None and not (np.isfinite(out["H2"]).any() and np.isfinite(out["H4"]).any()):
        out["A24"] = pd.to_numeric(d[a_col], errors="coerce")
    else:
        out["A24"] = safe_ratio_gap(out["H2"].to_numpy(), out["H4"].to_numpy())

    out["G24"] = pd.to_numeric(out["H2"], errors="coerce") - pd.to_numeric(out["H4"], errors="coerce")
    for n in [2, 3, 4]:
        out[f"NegH{n}"] = -pd.to_numeric(out[f"H{n}"], errors="coerce")

    if np.isfinite(pd.to_numeric(out["H3"], errors="coerce")).any():
        out["G23"] = out["H2"] - out["H3"]
        out["G34"] = out["H3"] - out["H4"]
        out["A23"] = safe_ratio_gap(out["H2"].to_numpy(), out["H3"].to_numpy())
        out["A34"] = safe_ratio_gap(out["H3"].to_numpy(), out["H4"].to_numpy())
    else:
        for c in ["G23", "G34", "A23", "A34"]:
            out[c] = np.nan

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["length", "A24"])
    out = out[out["length"] >= 5].copy()
    out["length"] = out["length"].astype(int)
    return out.reset_index(drop=True)


def read_calibration_texts(path: Path, max_texts: int, min_words: int) -> List[str]:
    texts: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = clean_text(line)
            if word_count(s) < int(min_words):
                continue
            texts.append(s)
            if max_texts and len(texts) >= int(max_texts):
                break
    return texts


def load_or_build_calibration(args, models, caches) -> pd.DataFrame:
    if args.calibration_csv:
        p = Path(args.calibration_csv).expanduser()
        if p.exists():
            return normalize_calibration_df(pd.read_csv(p), models, caches, max_rows=int(args.max_calib_rows))

    if args.calibration_text:
        p = Path(args.calibration_text).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Calibration text not found: {p}")
        texts = read_calibration_texts(p, max_texts=int(args.max_calib_texts), min_words=int(args.min_calib_words))
        feats = compute_features_for_texts(texts, models, caches)
        return feats.reset_index(drop=True)

    raise FileNotFoundError("Provide --calibration_csv or --calibration_text.")


def robust_scale(vals: np.ndarray, mode: str) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan")
    sd = float(np.nanstd(v, ddof=0))
    q75, q25 = np.nanpercentile(v, [75, 25])
    iqr_scale = float((q75 - q25) / 1.349) if np.isfinite(q75 - q25) else np.nan
    med = float(np.nanmedian(v))
    mad_scale = float(1.4826 * np.nanmedian(np.abs(v - med)))

    if mode == "iqr_std":
        candidates = [iqr_scale, sd]
    elif mode == "mad_std":
        candidates = [mad_scale, sd]
    elif mode == "iqr_mad_std":
        candidates = [iqr_scale, mad_scale, sd]
    else:
        raise ValueError(f"Unknown scale mode: {mode}")

    candidates = [c for c in candidates if np.isfinite(c) and c > EPS]
    return max(candidates) if candidates else 1.0


def local_calibrate(
    eval_lengths: np.ndarray,
    eval_values: np.ndarray,
    calib: pd.DataFrame,
    stat_col: str,
    min_neighbors: int,
    rel_window: float,
    scale_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c_len = calib["length"].to_numpy(dtype=float)
    c_log_len = np.log1p(c_len)
    c_val = pd.to_numeric(calib[stat_col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(c_len) & np.isfinite(c_log_len) & np.isfinite(c_val)
    c_len, c_log_len, c_val = c_len[mask], c_log_len[mask], c_val[mask]

    centers: List[float] = []
    scales: List[float] = []
    counts: List[int] = []
    zscores: List[float] = []

    for L, x in zip(np.asarray(eval_lengths, dtype=float), np.asarray(eval_values, dtype=float)):
        if not np.isfinite(L) or not np.isfinite(x) or L <= 0:
            centers.append(np.nan); scales.append(np.nan); counts.append(0); zscores.append(np.nan)
            continue
        lo = max(1.0, L * (1.0 - float(rel_window)))
        hi = L * (1.0 + float(rel_window))
        idx = np.where((c_len >= lo) & (c_len <= hi))[0]
        if len(idx) < int(min_neighbors):
            idx = np.argsort(np.abs(c_log_len - math.log1p(L)))[:int(min_neighbors)]
        vals = c_val[idx]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            centers.append(np.nan); scales.append(np.nan); counts.append(0); zscores.append(np.nan)
            continue
        center = float(np.nanmedian(vals))
        scale = robust_scale(vals, mode=scale_mode)
        centers.append(center)
        scales.append(scale)
        counts.append(int(vals.size))
        zscores.append(float((x - center) / (scale + EPS)))

    return np.asarray(zscores), np.asarray(centers), np.asarray(scales), np.asarray(counts)

# -----------------------------------------------------------------------------
# Metrics/audits
# -----------------------------------------------------------------------------

def tpr_at_fixed_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> Tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    human = s[y == 0]
    ai = s[y == 1]
    if human.size == 0 or ai.size == 0:
        return np.nan, np.nan, np.nan
    threshold = float(np.quantile(human, 1.0 - fpr))
    actual_fpr = float(np.mean(human >= threshold))
    tpr = float(np.mean(ai >= threshold))
    return threshold, actual_fpr, tpr


def evaluate_fixed_high_ai(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(y) & np.isfinite(s)
    y, s = y[mask], s[mask]
    out: Dict[str, Any] = {
        "num_rows": int(len(y)),
        "num_human": int(np.sum(y == 0)),
        "num_ai": int(np.sum(y == 1)),
        "direction": "higher=AI",
    }
    if len(y) < 4 or len(np.unique(y)) < 2 or len(np.unique(s)) < 2:
        for c in ["auroc", "auprc", "tpr_at_1fpr", "tpr_at_5fpr", "tpr_at_10fpr"]:
            out[c] = np.nan
        return out
    out["auroc"] = float(roc_auc_score(y, s))
    out["auprc"] = float(average_precision_score(y, s))
    for fpr in [0.01, 0.05, 0.10]:
        thr, actual, tpr = tpr_at_fixed_fpr(y, s, fpr)
        k = int(fpr * 100)
        out[f"threshold_{k}fpr"] = thr
        out[f"actual_fpr_{k}"] = actual
        out[f"tpr_at_{k}fpr"] = tpr
    return out


def evaluate_with_orientation_diagnostic(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    fixed = evaluate_fixed_high_ai(y_true, scores)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if len(y) >= 4 and len(np.unique(y)) == 2 and len(np.unique(s)) > 1:
        fixed["auroc_inverted_diagnostic"] = float(roc_auc_score(y, -s))
        fixed["auprc_inverted_diagnostic"] = float(average_precision_score(y, -s))
        if fixed["auroc"] >= fixed["auroc_inverted_diagnostic"]:
            fixed["best_orientation_diagnostic"] = "higher=AI"
            fixed["best_auroc_diagnostic"] = fixed["auroc"]
        else:
            fixed["best_orientation_diagnostic"] = "lower=AI"
            fixed["best_auroc_diagnostic"] = fixed["auroc_inverted_diagnostic"]
    else:
        fixed["auroc_inverted_diagnostic"] = np.nan
        fixed["auprc_inverted_diagnostic"] = np.nan
        fixed["best_orientation_diagnostic"] = "NA"
        fixed["best_auroc_diagnostic"] = np.nan
    return fixed


def aggregate_metrics(metrics: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    metric_cols = ["auroc", "auprc", "tpr_at_1fpr", "tpr_at_5fpr", "tpr_at_10fpr"]
    return metrics.groupby(list(group_cols), as_index=False)[metric_cols].mean(numeric_only=True)


def direction_shift_table(scores: pd.DataFrame, score_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    groups = list(scores.groupby(["dataset", "generator"], dropna=False))
    for (dataset, generator), g in groups:
        y = g["label"].astype(int).to_numpy()
        for col in score_cols:
            s = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            h = s[y == 0]
            a = s[y == 1]
            h = h[np.isfinite(h)]
            a = a[np.isfinite(a)]
            rows.append({
                "dataset": dataset,
                "generator": generator,
                "score": col,
                "human_mean": float(np.nanmean(h)) if h.size else np.nan,
                "ai_mean": float(np.nanmean(a)) if a.size else np.nan,
                "ai_minus_human_mean": float(np.nanmean(a) - np.nanmean(h)) if h.size and a.size else np.nan,
                "human_median": float(np.nanmedian(h)) if h.size else np.nan,
                "ai_median": float(np.nanmedian(a)) if a.size else np.nan,
                "ai_minus_human_median": float(np.nanmedian(a) - np.nanmedian(h)) if h.size and a.size else np.nan,
            })
    return pd.DataFrame(rows)


def length_dependence_table(scores: pd.DataFrame, score_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for (dataset, generator, label), g in scores.groupby(["dataset", "generator", "label"], dropna=False):
        L = pd.to_numeric(g["length"], errors="coerce").to_numpy(dtype=float)
        for col in score_cols:
            s = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(L) & np.isfinite(s)
            if mask.sum() < 3 or len(np.unique(L[mask])) < 2 or len(np.unique(s[mask])) < 2:
                corr = np.nan
            else:
                corr = float(np.corrcoef(np.log1p(L[mask]), s[mask])[0, 1])
            rows.append({
                "dataset": dataset,
                "generator": generator,
                "label": int(label),
                "label_name": "human" if int(label) == 0 else "ai",
                "score": col,
                "pearson_corr_with_log_length": corr,
                "num_rows": int(mask.sum()),
            })
    return pd.DataFrame(rows)


def calibration_coverage_table(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, generator), g in scores.groupby(["dataset", "generator"], dropna=False):
        cov: Dict[str, Any] = {"dataset": dataset, "generator": generator, "rows": int(len(g))}
        for c in [x for x in g.columns if x.endswith("_neighbors")]:
            vals = pd.to_numeric(g[c], errors="coerce")
            cov[f"{c}_min"] = float(vals.min()) if vals.notna().any() else np.nan
            cov[f"{c}_median"] = float(vals.median()) if vals.notna().any() else np.nan
            cov[f"{c}_mean"] = float(vals.mean()) if vals.notna().any() else np.nan
        rows.append(cov)
    return pd.DataFrame(rows)


def write_leakage_report(path: Path, scores: pd.DataFrame, calib: pd.DataFrame) -> None:
    eval_hashes = set(scores["text_hash"].dropna().astype(str)) if "text_hash" in scores.columns else set()
    calib_hashes = set(calib["text_hash"].dropna().astype(str)) if "text_hash" in calib.columns else set()
    calib_hashes.discard("")
    overlap = eval_hashes & calib_hashes
    lines = []
    lines.append("HRCG calibration/evaluation leakage audit")
    lines.append("=" * 60)
    lines.append(f"Evaluation hashes available : {len(eval_hashes):,}")
    lines.append(f"Calibration hashes available: {len(calib_hashes):,}")
    if not calib_hashes:
        lines.append("Status: NOT AUDITABLE from the calibration CSV because no text/hash column was available.")
        lines.append("Recommendation: keep/save calibration text_hash in the calibration feature CSV.")
    else:
        lines.append(f"Exact hash overlap: {len(overlap):,}")
        lines.append("Status: PASS" if len(overlap) == 0 else "Status: FAIL/POTENTIAL LEAKAGE")
        if overlap:
            lines.append("First overlapping hashes:")
            for h in sorted(list(overlap))[:50]:
                lines.append(f"- {h}")
    path.write_text("\n".join(lines), encoding="utf-8")


def latex_table(df: pd.DataFrame, cols: Sequence[str], caption: str, label: str) -> str:
    use = df[list(cols)].copy()
    for c in use.columns:
        if pd.api.types.is_float_dtype(use[c]):
            use[c] = use[c].map(lambda x: "--" if pd.isna(x) else f"{float(x):.3f}")
    body = use.to_latex(index=False, escape=False)
    return f"% {caption}\n% \\label{{{label}}}\n" + body + "\n"


def write_recommendation(path: Path, overall: pd.DataFrame, direction: pd.DataFrame, length_dep: pd.DataFrame) -> None:
    lines = []
    lines.append("HRCG methodology recommendation")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Primary paper methods: HRCG and the signed length-conditioned HRCG-S score.")
    lines.append("The final HRCG-S parameters are rho=0.25 and k=100, selected on Writing.")
    lines.append("Use diagnostic variants as ablations rather than silently replacing the declared method.")
    lines.append("")

    def get_auroc(method: str) -> float:
        hit = overall[overall["method"] == method]
        return float(hit.iloc[0]["auroc"]) if not hit.empty and pd.notna(hit.iloc[0]["auroc"]) else np.nan

    for method in ["HRCG", "HRCG-S", "HRCG-S-Abs", "NegH2", "NegH4", "G24"]:
        lines.append(f"{method:16s} AUROC={get_auroc(method):.6f}")

    signed = get_auroc("HRCG-S")
    absolute = get_auroc("HRCG-S-Abs")
    raw = get_auroc("HRCG")
    lines.append("")

    if np.isfinite(signed) and np.isfinite(absolute):
        if signed >= absolute:
            lines.append(
                "Decision: signed HRCG-S is at least as strong as the absolute "
                "human-null anomaly score."
            )
        else:
            lines.append(
                "Warning: the absolute anomaly score is stronger than signed "
                "HRCG-S in this run; report this diagnostic honestly."
            )

    if np.isfinite(signed) and np.isfinite(raw):
        lines.append(f"HRCG-S minus HRCG AUROC: {signed - raw:.6f}")

    signed_shift = direction[direction["score"] == "HRCG-S"].copy()
    if not signed_shift.empty:
        positive = int((signed_shift["ai_minus_human_median"] > 0).sum())
        total = int(signed_shift["ai_minus_human_median"].notna().sum())
        lines.append(
            f"Signed median shift positive in {positive}/{total} "
            "dataset-generator conditions."
        )
        if total and positive < total:
            lines.append(
                "Warning: the signed direction is not positive in every "
                "condition; retain condition-level reporting."
            )

    raw_length = (
        length_dep[length_dep["score"] == "HRCG"]
        ["pearson_corr_with_log_length"]
        .abs()
        .mean()
    )
    standardized_length = (
        length_dep[length_dep["score"] == "HRCG-S"]
        ["pearson_corr_with_log_length"]
        .abs()
        .mean()
    )

    if pd.notna(raw_length) and pd.notna(standardized_length):
        lines.append(
            "Mean |corr(score, log length)| "
            f"HRCG={raw_length:.6f}, HRCG-S={standardized_length:.6f}."
        )
        if standardized_length < raw_length:
            lines.append(
                "Decision: length-conditioned human-null standardization "
                "reduces length dependence."
            )
        else:
            lines.append(
                "Warning: HRCG-S did not reduce mean absolute length "
                "correlation in this run."
            )

    lines.append("")
    lines.append("Recommended paper terminology:")
    lines.append("- HRCG: Human-Reference N-Gram Cross-Order Gain.")
    lines.append("- HRCG-S: length-conditioned human-null standardized signed HRCG.")
    lines.append("- Treat order-pair, H-only, and absolute-score variants as ablations.")
    path.write_text("\n".join(lines), encoding="utf-8")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_list(values: Optional[List[str]], default: List[str]) -> List[str]:
    if not values:
        return default[:]
    out: List[str] = []
    for v in values:
        for part in str(v).split(","):
            p = part.strip()
            if p:
                out.append(p)
    return out


def discover_raw_files(raw_dir: Path) -> List[Tuple[str, str, Path]]:
    files = sorted(raw_dir.glob("*.raw_data.json"))
    out = []
    for p in files:
        try:
            dataset, generator = parse_raw_filename(p)
            out.append((dataset, generator, p))
        except Exception:
            continue
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="datasets_table7_source_all")
    p.add_argument("--out_dir", default="outputs_hpd/hrcg_clean_method_audit")
    p.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS, help="Defaults to the final paper scope; use 'auto' to scan all raw files.")
    p.add_argument("--generators", nargs="*", default=DEFAULT_GENERATORS, help="Defaults to the final paper scope; use 'auto' to scan all raw files.")
    p.add_argument("--limit_per_condition", type=int, default=0, help="Optional balanced total rows per condition.")
    p.add_argument("--seed", type=int, default=1337)

    p.add_argument("--kenlm_2", required=True)
    p.add_argument("--kenlm_4", required=True)
    p.add_argument("--kenlm_3", default="", help="Optional. Enables 2/3/4 order-pair ablations.")

    p.add_argument("--calibration_csv", default="")
    p.add_argument("--calibration_text", default="")
    p.add_argument("--max_calib_rows", type=int, default=0)
    p.add_argument("--max_calib_texts", type=int, default=10000)
    p.add_argument("--min_calib_words", type=int, default=20)
    p.add_argument("--min_calib_size", type=int, default=1000)
    p.add_argument(
        "--min_neighbors",
        type=int,
        default=FINAL_MIN_NEIGHBORS,
        help=(
            "Fallback nearest-length calibration count. "
            "Final Writing-selected setting: 100."
        ),
    )
    p.add_argument(
        "--rel_length_window",
        type=float,
        default=FINAL_REL_LENGTH_WINDOW,
        help=(
            "Relative length-window width. "
            "Final Writing-selected setting: 0.25."
        ),
    )
    p.add_argument(
        "--length_match_tokenizer",
        default="",
        help=(
            "Tokenizer path/name used by the neural baseline. For the final fairness "
            "check use EleutherAI/gpt-neo-2.7B or its local directory."
        ),
    )
    p.add_argument(
        "--max_model_tokens",
        type=int,
        default=0,
        help=(
            "Optional candidate-text cap in tokenizer tokens. Use 768 for the "
            "matched-length audit; 0 preserves the original full-text HRCG run."
        ),
    )
    p.add_argument(
        "--allow_tokenizer_download",
        action="store_true",
        help="Allow tokenizer download. Omit for offline/local-only loading.",
    )
    p.add_argument("--scale_mode", choices=["iqr_std", "mad_std", "iqr_mad_std"], default="iqr_std")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    print("=" * 90)
    print("HRCG/HRCG-S clean methodology audit")
    print("Output:", out_dir)
    print(
        "HRCG-S configuration: "
        f"rho={float(args.rel_length_window):.2f}, "
        f"k={int(args.min_neighbors)}, "
        f"scale={args.scale_mode}"
    )
    print("=" * 90)

    if int(args.max_model_tokens) < 0:
        raise ValueError("--max_model_tokens must be >= 0.")
    if int(args.max_model_tokens) > 0 and not args.length_match_tokenizer:
        raise ValueError(
            "Provide --length_match_tokenizer when --max_model_tokens is greater than zero."
        )

    length_match_tokenizer = load_length_match_tokenizer(
        args.length_match_tokenizer,
        allow_download=bool(args.allow_tokenizer_download),
    )
    if length_match_tokenizer is not None:
        print(
            "Matched-length candidate preprocessing: "
            f"tokenizer={args.length_match_tokenizer}, "
            f"max_model_tokens={int(args.max_model_tokens)}, "
            "local_files_only="
            f"{not bool(args.allow_tokenizer_download)}"
        )
    else:
        print("Matched-length candidate preprocessing: disabled (full text).")

    if not (0.0 <= float(args.rel_length_window) < 1.0):
        raise ValueError("--rel_length_window must satisfy 0 <= rho < 1.")
    if int(args.min_neighbors) < 2:
        raise ValueError("--min_neighbors must be at least 2.")

    models = {
        2: load_kenlm_model(args.kenlm_2),
        3: load_kenlm_model(args.kenlm_3) if args.kenlm_3 else None,
        4: load_kenlm_model(args.kenlm_4),
    }
    caches = {2: {}, 3: {}, 4: {}}

    calib = load_or_build_calibration(args, models, caches)
    if len(calib) < int(args.min_calib_size):
        raise RuntimeError(f"Calibration too small: {len(calib)} rows < {args.min_calib_size}")
    calib.to_csv(out_dir / "gramguard_audit_calibration_used.csv", index=False)
    print(f"Calibration rows: {len(calib):,}")

    run_config = {
        "paper_method_raw": "HRCG",
        "paper_method_standardized": "HRCG-S",
        "rel_length_window_rho": float(args.rel_length_window),
        "fallback_neighbors_k": int(args.min_neighbors),
        "scale_mode": str(args.scale_mode),
        "calibration_rows": int(len(calib)),
        "parameter_selection_domain": "Writing",
        "candidate_length_matching_enabled": bool(int(args.max_model_tokens) > 0),
        "candidate_length_match_tokenizer": str(args.length_match_tokenizer),
        "candidate_max_model_tokens": int(args.max_model_tokens),
        "candidate_add_special_tokens": False,
        "calibration_recomputed_after_truncation": False,
        "matches_final_selected_configuration": bool(
            math.isclose(
                float(args.rel_length_window),
                FINAL_REL_LENGTH_WINDOW,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            and int(args.min_neighbors) == FINAL_MIN_NEIGHBORS
        ),
    }
    (out_dir / "gramguard_audit_run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    datasets = [d.lower() for d in parse_list(args.datasets, DEFAULT_DATASETS)]
    generators = [normalize_generator(g) for g in parse_list(args.generators, DEFAULT_GENERATORS)]

    tasks: List[Tuple[str, str, Path]] = []
    if "auto" in datasets or "auto" in generators:
        tasks = discover_raw_files(raw_dir)
    else:
        for d in datasets:
            for g in generators:
                rp = find_raw_file(raw_dir, d, g)
                if rp is not None:
                    tasks.append((d, normalize_generator(g), rp))
                else:
                    print(f"[MISS] {d}/{g}")
    if not tasks:
        raise RuntimeError(f"No raw files found in {raw_dir}")

    # Explicit matched-subset runs must be complete. Never continue silently
    # after missing generator files because that changes the reported macro
    # averages and invalidates comparison with the declared benchmark.
    if "auto" not in datasets and "auto" not in generators:
        expected_pairs = {
            (dataset, normalize_generator(generator))
            for dataset in datasets
            for generator in generators
        }
        observed_pairs = {
            (dataset, normalize_generator(generator))
            for dataset, generator, _ in tasks
        }
        missing_pairs = sorted(expected_pairs.difference(observed_pairs))
        unexpected_pairs = sorted(observed_pairs.difference(expected_pairs))

        if missing_pairs or unexpected_pairs:
            lines = [
                "Explicit matched-subset validation failed.",
                f"Expected conditions: {len(expected_pairs)}",
                f"Resolved conditions: {len(observed_pairs)}",
            ]
            if missing_pairs:
                lines.append("Missing conditions:")
                lines.extend(
                    f"  - {dataset}/{generator}"
                    for dataset, generator in missing_pairs
                )
            if unexpected_pairs:
                lines.append("Unexpected conditions:")
                lines.extend(
                    f"  - {dataset}/{generator}"
                    for dataset, generator in unexpected_pairs
                )
            raise RuntimeError("\n".join(lines))

    print(f"Raw-file tasks found: {len(tasks):,}")
    task_counts = pd.DataFrame([{"dataset": d, "generator": g, "raw_file": p.name} for d, g, p in tasks])
    print(task_counts.groupby("dataset").size().to_string())
    task_counts.to_csv(out_dir / "gramguard_audit_raw_file_inventory.csv", index=False)

    score_parts: List[pd.DataFrame] = []
    for dataset, generator, raw_path in tasks:
        df = load_raw_data(raw_path, dataset=dataset, generator=generator)
        df = balanced_limit(df, args.limit_per_condition, seed=args.seed)
        if df.empty or df["label"].nunique() < 2:
            print(f"[SKIP] {dataset}/{generator}: no balanced labels")
            continue
        df = apply_model_token_cap(
            df,
            tokenizer=length_match_tokenizer,
            max_model_tokens=int(args.max_model_tokens),
        )
        n_truncated = int(df["was_truncated_768"].fillna(False).astype(bool).sum())
        print(
            f"[SCORE] {dataset:8s} {generator:18s} rows={len(df):5d} "
            f"truncated={n_truncated:4d} file={raw_path.name}"
        )
        feats = compute_features_for_texts(df["scoring_text"].tolist(), models, caches)
        merged = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
        score_parts.append(merged)

    scores = pd.concat(score_parts, ignore_index=True)
    truncation_summary = truncation_summary_table(scores)
    if not truncation_summary.empty:
        overall_trunc = truncation_summary[truncation_summary["level"] == "overall"].iloc[0]
        print(
            "Candidate truncation audit: "
            f"{int(overall_trunc['truncated_rows']):,}/{int(overall_trunc['rows']):,} "
            f"texts truncated ({100.0 * float(overall_trunc['truncated_fraction']):.3f}%)."
        )

    # Length-condition the main HRCG score and available ablation statistics.
    raw_stats = ["A24", "G24", "NegH2", "NegH4"]
    if np.isfinite(pd.to_numeric(scores["H3"], errors="coerce")).any() and np.isfinite(pd.to_numeric(calib["H3"], errors="coerce")).any():
        raw_stats.extend(["A23", "A34", "G23", "G34", "NegH3"])

    for stat in raw_stats:
        if stat not in scores.columns or stat not in calib.columns:
            continue
        z, center, scale, nn = local_calibrate(
            eval_lengths=scores["length"].to_numpy(dtype=float),
            eval_values=pd.to_numeric(scores[stat], errors="coerce").to_numpy(dtype=float),
            calib=calib,
            stat_col=stat,
            min_neighbors=int(args.min_neighbors),
            rel_window=float(args.rel_length_window),
            scale_mode=str(args.scale_mode),
        )
        if stat == "A24":
            prefix = "LC24"
        else:
            prefix = f"LC_{stat}"
        scores[f"{prefix}_signed"] = z
        scores[f"{prefix}_abs"] = np.abs(z)
        scores[f"{prefix}_center"] = center
        scores[f"{prefix}_scale"] = scale
        scores[f"{prefix}_neighbors"] = nn

    # Final paper-facing method names.
    scores["HRCG"] = scores["A24"]
    scores["HRCG-S"] = scores["LC24_signed"]
    scores["HRCG-S-Abs"] = scores["LC24_abs"]

    # Metrics. Internal A24/LC24 columns remain in the score CSV for exact
    # reproducibility, while paper-facing tables use HRCG/HRCG-S.
    method_cols = [
        "HRCG", "HRCG-S", "HRCG-S-Abs",
        "G24", "LC_G24_signed", "LC_G24_abs", "NegH2", "NegH4",
        "LC_NegH2_signed", "LC_NegH4_signed",
    ]
    if "A23" in scores.columns and np.isfinite(pd.to_numeric(scores["A23"], errors="coerce")).any():
        method_cols.extend(["A23", "A34", "LC_A23_signed", "LC_A34_signed", "NegH3"])
    method_cols = [c for c in method_cols if c in scores.columns]

    metric_rows: List[Dict[str, Any]] = []
    for (dataset, generator), g in scores.groupby(["dataset", "generator"], dropna=False):
        y = g["label"].astype(int).to_numpy()
        for col in method_cols:
            row = {"dataset": dataset, "generator": generator, "method": col}
            row.update(evaluate_with_orientation_diagnostic(y, pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)))
            metric_rows.append(row)
    condition_metrics = pd.DataFrame(metric_rows)
    overall_metrics = aggregate_metrics(condition_metrics, ["method"]).sort_values("auroc", ascending=False)
    dataset_metrics = aggregate_metrics(condition_metrics, ["dataset", "method"]).sort_values(["dataset", "auroc"], ascending=[True, False])
    generator_metrics = aggregate_metrics(condition_metrics, ["generator", "method"]).sort_values(["generator", "auroc"], ascending=[True, False])

    direction = direction_shift_table(scores, method_cols)
    length_dep = length_dependence_table(scores, method_cols)
    coverage = calibration_coverage_table(scores)

    # Save outputs.
    scores.to_csv(out_dir / "gramguard_audit_all_scores.csv", index=False)
    if not truncation_summary.empty:
        truncation_summary.to_csv(
            out_dir / "gramguard_audit_truncation_summary.csv",
            index=False,
        )
        overall_row = truncation_summary[truncation_summary["level"] == "overall"].iloc[0]
        report_lines = [
            "HRCG matched-length candidate audit",
            "=" * 60,
            f"Tokenizer: {args.length_match_tokenizer or 'disabled'}",
            f"Maximum candidate model tokens: {int(args.max_model_tokens)}",
            f"Total candidate texts: {int(overall_row['rows']):,}",
            f"Truncated candidate texts: {int(overall_row['truncated_rows']):,}",
            f"Truncated fraction: {100.0 * float(overall_row['truncated_fraction']):.6f}%",
            f"Maximum original model-token length: {float(overall_row['max_original_model_tokens']):.0f}",
            "Calibration table was kept fixed; only evaluation candidates were capped.",
        ]
        (out_dir / "gramguard_audit_truncation_report.txt").write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )
    condition_metrics.to_csv(out_dir / "gramguard_audit_condition_metrics.csv", index=False)
    overall_metrics.to_csv(out_dir / "gramguard_audit_overall_metrics.csv", index=False)
    dataset_metrics.to_csv(out_dir / "gramguard_audit_dataset_metrics.csv", index=False)
    generator_metrics.to_csv(out_dir / "gramguard_audit_generator_metrics.csv", index=False)
    direction.to_csv(out_dir / "gramguard_audit_direction_shift.csv", index=False)
    length_dep.to_csv(out_dir / "gramguard_audit_length_dependence.csv", index=False)
    coverage.to_csv(out_dir / "gramguard_audit_calibration_coverage.csv", index=False)
    write_leakage_report(out_dir / "gramguard_audit_leakage.txt", scores, calib)
    write_recommendation(out_dir / "gramguard_audit_recommendation.txt", overall_metrics, direction, length_dep)

    # LaTeX snippets for quick paper/appendix use.
    latex_parts = []
    show_methods = [
        method
        for method in ["HRCG", "HRCG-S", "HRCG-S-Abs", "NegH2", "NegH4", "G24"]
        if method in set(overall_metrics["method"])
    ]
    latex_parts.append(latex_table(
        overall_metrics[
            overall_metrics["method"].isin(show_methods)
        ].sort_values("auroc", ascending=False),
        ["method", "auroc", "auprc", "tpr_at_1fpr", "tpr_at_5fpr", "tpr_at_10fpr"],
        "HRCG methodology audit: overall metric comparison.",
        "tab:hrcg_method_audit_overall",
    ))
    latex_parts.append(latex_table(
        dataset_metrics[
            dataset_metrics["method"].isin(["HRCG", "HRCG-S", "HRCG-S-Abs"])
        ],
        ["dataset", "method", "auroc", "auprc", "tpr_at_5fpr", "tpr_at_10fpr"],
        "HRCG methodology audit: dataset-level comparison.",
        "tab:hrcg_method_audit_dataset",
    ))
    Path(out_dir / "gramguard_audit_tables.tex").write_text(
        "\n".join(latex_parts),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - start
    print("\nTop overall metrics:")
    print(overall_metrics.head(20).to_string(index=False))
    print(f"\nDone in {elapsed:.2f}s. Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
