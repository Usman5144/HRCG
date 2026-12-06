#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate and reproduce the final paper-facing HRCG/HRCG-S results."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINAL_DATASETS = ["reddit", "xsum"]
FINAL_GENERATORS = [
    "claude-3-haiku", "deepseek-v3", "gemini-2.5-pro",
    "gpt-3.5-turbo", "gpt-4", "gpt-4-turbo", "qwen3-235b-a22b",
]
METRICS = ["auroc", "auprc", "tpr_at_1fpr", "tpr_at_5fpr", "tpr_at_10fpr"]
EXPECTED = {
    "HRCG": [0.843, 0.823, 0.241, 0.475, 0.587],
    "HRCG-S": [0.869, 0.849, 0.260, 0.504, 0.632],
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def main() -> None:
    scores = pd.read_csv(RESULTS / "hrcg_all_scores.csv.gz")
    condition = pd.read_csv(RESULTS / "hrcg_condition_metrics.csv")
    calibration = pd.read_csv(RESULTS / "human_null_calibration_10000.csv.gz")

    if len(scores) != 4200:
        fail(f"Expected 4,200 score rows, found {len(scores):,}.")
    if sorted(scores["dataset"].unique()) != sorted(FINAL_DATASETS):
        fail("Dataset scope mismatch.")
    if sorted(scores["generator"].unique()) != sorted(FINAL_GENERATORS):
        fail("Generator scope mismatch.")
    counts = scores.groupby(["dataset", "generator", "label"]).size().unstack(fill_value=0)
    if len(counts) != 14 or not ((counts[0] == 150).all() and (counts[1] == 150).all()):
        fail("Every condition must contain 150 human and 150 AI rows.")
    if len(calibration) != 10000:
        fail("Expected 10,000 human calibration rows.")

    print("=" * 86)
    print("FINAL HRCG/HRCG-S PAPER REPRODUCTION")
    print("=" * 86)
    print("Evaluation rows : 4,200")
    print("Conditions      : 14")
    print("Generators      : 7")

    print("\nOverall macro-averages")
    for method in ["HRCG", "HRCG-S"]:
        d = condition[condition["method"] == method]
        values = [float(d[m].mean()) for m in METRICS]
        rounded = [round(v, 3) for v in values]
        if rounded != EXPECTED[method]:
            fail(f"{method} mismatch: got {rounded}, expected {EXPECTED[method]}.")
        print(f"{method:7s}: " + "  ".join(f"{v:.3f}" for v in values))

    print("\nDataset AUROC/AUPRC")
    for dataset in FINAL_DATASETS:
        for method in ["HRCG", "HRCG-S"]:
            d = condition[(condition["dataset"] == dataset) & (condition["method"] == method)]
            print(f"{dataset:6s} {method:7s}: {d.auroc.mean():.3f} / {d.auprc.mean():.3f}")

    print("\nComponent analysis")
    component_map = [("-H2", "NegH2"), ("-H4", "NegH4"), ("H2-H4", "G24"),
                     ("HRCG", "HRCG"), ("HRCG-S", "HRCG-S")]
    for label, method in component_map:
        d = condition[condition["method"] == method]
        print(f"{label:7s}: {d.auroc.mean():.3f}  {d.auprc.mean():.3f}  {d.tpr_at_5fpr.mean():.3f}")

    print("\nOrder-pair analysis")
    for pair, method in [("2--3", "LC_A23_signed"), ("2--4", "HRCG-S"), ("3--4", "LC_A34_signed")]:
        d = condition[condition["method"] == method]
        print(f"{pair}: " + "  ".join(f"{d[m].mean():.3f}" for m in METRICS))

    work = scores[["length", "label", "HRCG", "HRCG-S"]].copy()
    work["bin"] = pd.qcut(work["length"], q=5, duplicates="drop")
    print("\nLength-quantile AUROC")
    total = 0
    for _, g in work.groupby("bin", observed=True, sort=True):
        total += len(g)
        label = f"{int(g.length.min())}--{int(g.length.max())}"
        print(f"{label:9s} N={len(g):3d}  HRCG={roc_auc_score(g.label, g.HRCG):.3f}  "
              f"HRCG-S={roc_auc_score(g.label, g['HRCG-S']):.3f}")
    if total != 4200:
        fail("Length bins do not sum to 4,200.")

    calib_lengths = calibration["length"].to_numpy(dtype=int)
    raw_counts = []
    for L in scores["length"].to_numpy(dtype=int):
        lo = max(1.0, 0.75 * float(L))
        hi = 1.25 * float(L)
        raw_counts.append(int(np.sum((calib_lengths >= lo) & (calib_lengths <= hi))))
    raw_counts = np.asarray(raw_counts)
    final_counts = np.where(raw_counts < 100, 100, raw_counts)
    fallback = raw_counts < 100
    print("\nNeighborhood audit")
    print(f"Direct rows : {(~fallback).sum():,} ({100*(~fallback).mean():.1f}%)")
    print(f"Fallback    : {fallback.sum():,} ({100*fallback.mean():.1f}%)")
    print(f"Mean/median : {final_counts.mean():.1f} / {np.median(final_counts):.0f}")
    print(f"Min/max     : {final_counts.min():,} / {final_counts.max():,}")

    print("\nSTATUS: PASS — package matches the final seven-generator submission scope.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STATUS: FAIL — {exc}", file=sys.stderr)
        raise
