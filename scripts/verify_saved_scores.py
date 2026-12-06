#!/usr/bin/env python3
"""Independently verify original HRCG metrics from frozen scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

METHODS = [
    "NegH2", "NegH4", "G24",
    "HRCG", "HRCG-S",
    "LC_A23_signed", "LC_A34_signed"
]

LEVELS = [1, 5, 10]
KEYS = ["dataset", "generator", "method"]

METRICS = [
    "auroc", "auprc",
    "tpr_at_1fpr", "tpr_at_5fpr", "tpr_at_10fpr"
]

def main():
    scores = pd.read_csv(
        RESULTS / "hrcg_all_scores.csv.gz"
    )

    saved = pd.read_csv(
        RESULTS / "hrcg_condition_metrics.csv"
    )

    calibration = pd.read_csv(
        RESULTS / "human_null_calibration_10000.csv.gz"
    )

    assert len(scores) == 4200
    assert len(calibration) == 10000

    rows = []

    for (dataset, generator), g in scores.groupby(
        ["dataset", "generator"]
    ):
        y = g.label.to_numpy(dtype=int)

        assert len(g) == 300
        assert np.sum(y == 0) == 150
        assert np.sum(y == 1) == 150

        for method in METHODS:
            s = g[method].to_numpy(dtype=float)

            assert np.isfinite(s).all()

            human = s[y == 0]
            ai = s[y == 1]

            row = {
                "dataset": dataset,
                "generator": generator,
                "method": method,
                "auroc": roc_auc_score(y, s),
                "auprc": average_precision_score(y, s)
            }

            for level in LEVELS:
                threshold = np.quantile(
                    human,
                    1.0 - level / 100,
                    method="linear"
                )

                row[f"tpr_at_{level}fpr"] = float(
                    np.mean(ai >= threshold)
                )

                row[f"actual_fpr_{level}"] = float(
                    np.mean(human >= threshold)
                )

            rows.append(row)

    actual = pd.DataFrame(rows).set_index(KEYS)

    reference = saved[
        saved.method.isin(METHODS)
    ].set_index(KEYS)

    assert len(actual) == len(reference) == 98
    assert actual.index.is_unique
    assert reference.index.is_unique
    assert set(actual.index) == set(reference.index)

    reference = reference.reindex(actual.index)

    total = 0

    for metric in METRICS:
        errors = (
            actual[metric] - reference[metric]
        ).abs()

        assert np.isfinite(errors).all()

        maximum = float(errors.max())

        if maximum > 1e-10:
            raise RuntimeError(
                f"Metric mismatch: {metric}: {maximum}"
            )

        print(
            f"PASS: {metric:18s} "
            f"N={len(errors)} max_error={maximum:.3e}"
        )

        total += len(errors)

    print()
    print("MACRO-AVERAGED METRICS")

    macro = actual.reset_index().groupby("method")

    print(
        macro[METRICS].mean().loc[METHODS].to_string()
    )

    print()
    print("ACHIEVED EMPIRICAL FPR")

    for level in LEVELS:
        v = actual[f"actual_fpr_{level}"]

        print(
            f"Nominal {level}%: "
            f"mean={100*v.mean():.6f}% "
            f"min={100*v.min():.6f}% "
            f"max={100*v.max():.6f}%"
        )

    human_counts = (
        scores[scores.label == 0]
        .groupby("dataset").text_hash.nunique()
        .to_dict()
    )

    assert human_counts == {
        "reddit": 445,
        "xsum": 595
    }

    print()
    print(f"PASS: {total}/{total} metric comparisons")
    print("Evaluation records: 4200")
    print("Human calibration records: 10000")
    print("Model inference: NONE")

if __name__ == "__main__":
    main()
