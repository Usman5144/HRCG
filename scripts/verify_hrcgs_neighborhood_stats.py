#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify HRCG-S window usage, fallback usage, and average "
            "calibration-neighborhood size."
        )
    )
    parser.add_argument(
        "--calibration_csv",
        required=True,
        help="CSV containing the final human-only calibration table.",
    )
    parser.add_argument(
        "--evaluation_csv",
        required=True,
        help="CSV containing all final evaluation rows.",
    )
    parser.add_argument(
        "--calibration_length_col",
        default="length",
        help="Calibration length-column name. Default: length",
    )
    parser.add_argument(
        "--evaluation_length_col",
        default="length",
        help="Evaluation length-column name. Default: length",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=0.25,
        help="Relative length-window width. Default: 0.25",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=100,
        help="Minimum neighborhood support. Default: 100",
    )
    parser.add_argument(
        "--expected_calibration_rows",
        type=int,
        default=10000,
        help="Expected calibration rows. Default: 10000",
    )
    parser.add_argument(
        "--expected_evaluation_rows",
        type=int,
        default=4200,
        help="Expected evaluation rows. Default: 4200",
    )
    return parser.parse_args()


def validate_lengths(
    dataframe: pd.DataFrame,
    column: str,
    table_name: str,
) -> np.ndarray:
    if column not in dataframe.columns:
        raise KeyError(
            f"{table_name} does not contain column {column!r}. "
            f"Available columns: {list(dataframe.columns)}"
        )

    values = pd.to_numeric(dataframe[column], errors="coerce").to_numpy(
        dtype=float
    )

    if not np.all(np.isfinite(values)):
        bad_count = int(np.sum(~np.isfinite(values)))
        raise ValueError(
            f"{table_name} contains {bad_count} invalid length values."
        )

    if np.any(values < 1):
        raise ValueError(
            f"{table_name} contains lengths smaller than one."
        )

    if not np.all(values == np.floor(values)):
        raise ValueError(
            f"{table_name} contains non-integer word counts."
        )

    return values.astype(np.int64)


def main() -> None:
    args = parse_args()

    calibration_path = Path(args.calibration_csv)
    evaluation_path = Path(args.evaluation_csv)

    if not calibration_path.is_file():
        raise FileNotFoundError(calibration_path)

    if not evaluation_path.is_file():
        raise FileNotFoundError(evaluation_path)

    calibration_df = pd.read_csv(calibration_path)
    evaluation_df = pd.read_csv(evaluation_path)

    if len(calibration_df) != args.expected_calibration_rows:
        raise ValueError(
            "Calibration-row mismatch: "
            f"expected {args.expected_calibration_rows:,}, "
            f"found {len(calibration_df):,}."
        )

    if len(evaluation_df) != args.expected_evaluation_rows:
        raise ValueError(
            "Evaluation-row mismatch: "
            f"expected {args.expected_evaluation_rows:,}, "
            f"found {len(evaluation_df):,}."
        )

    calibration_lengths = validate_lengths(
        calibration_df,
        args.calibration_length_col,
        "Calibration table",
    )
    evaluation_lengths = validate_lengths(
        evaluation_df,
        args.evaluation_length_col,
        "Evaluation table",
    )

    if len(calibration_lengths) < args.k:
        raise ValueError(
            f"Calibration table has fewer than k={args.k} rows."
        )

    window_counts: list[int] = []
    final_counts: list[int] = []
    fallback_flags: list[bool] = []

    for length in evaluation_lengths:
        lower = max(1.0, (1.0 - args.rho) * float(length))
        upper = (1.0 + args.rho) * float(length)

        inside_window = (
            (calibration_lengths >= lower)
            & (calibration_lengths <= upper)
        )
        window_count = int(np.sum(inside_window))
        uses_fallback = window_count < args.k

        # The nearest-log-length fallback contains exactly k examples.
        final_count = args.k if uses_fallback else window_count

        window_counts.append(window_count)
        final_counts.append(final_count)
        fallback_flags.append(uses_fallback)

    window_counts_array = np.asarray(window_counts, dtype=np.int64)
    final_counts_array = np.asarray(final_counts, dtype=np.int64)
    fallback_array = np.asarray(fallback_flags, dtype=bool)

    total = len(evaluation_lengths)
    fallback_n = int(np.sum(fallback_array))
    direct_window_n = total - fallback_n

    direct_window_pct = 100.0 * direct_window_n / total
    fallback_pct = 100.0 * fallback_n / total
    average_final_size = float(np.mean(final_counts_array))

    print("=" * 78)
    print("HRCG-S NEIGHBORHOOD VERIFICATION")
    print("=" * 78)
    print(f"Calibration rows              : {len(calibration_df):,}")
    print(f"Evaluation rows               : {total:,}")
    print(f"rho                           : {args.rho}")
    print(f"k                             : {args.k}")
    print("-" * 78)
    print(f"Complete-window rows          : {direct_window_n:,}")
    print(f"Complete-window percentage    : {direct_window_pct:.6f}%")
    print(f"Rounded manuscript percentage : {direct_window_pct:.1f}%")
    print()
    print(f"Fallback rows                 : {fallback_n:,}")
    print(f"Fallback percentage           : {fallback_pct:.6f}%")
    print(f"Rounded manuscript percentage : {fallback_pct:.1f}%")
    print()
    print(f"Average final support         : {average_final_size:.6f}")
    print(f"Rounded manuscript average    : {average_final_size:.0f}")
    print(f"Median final support          : {np.median(final_counts_array):.1f}")
    print(f"Minimum final support         : {np.min(final_counts_array):,}")
    print(f"Maximum final support         : {np.max(final_counts_array):,}")
    print("-" * 78)
    print(f"Minimum raw window count      : {np.min(window_counts_array):,}")
    print(f"Maximum raw window count      : {np.max(window_counts_array):,}")
    print("=" * 78)

    print("\nSuggested manuscript statement:")
    print(
        f"Across the {total:,} evaluation texts, "
        f"{direct_window_pct:.1f}\\% use all calibration examples within "
        f"the relative-length window, while {fallback_pct:.1f}\\% activate "
        f"the nearest-length fallback, yielding "
        f"{average_final_size:.0f} human calibration examples per final "
        f"neighborhood on average."
    )


if __name__ == "__main__":
    main()