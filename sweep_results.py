"""CSV persistence and console summaries for multi-run collusion sweeps."""

from __future__ import annotations

import os

import pandas as pd


def save_raw_and_summary_csvs(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    raw_path: str,
    summary_path: str,
) -> None:
    """Write per-trial and aggregated tables; print paths (SRP: I/O only)."""
    for p in (raw_path, summary_path):
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
    df.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    print("Saved:", raw_path)
    print("Saved:", summary_path)


def print_summary_overview(
    title: str,
    summary: pd.DataFrame,
    *,
    max_rows: int | None = None,
) -> None:
    print(title)
    disp = summary if max_rows is None else summary.head(max_rows)
    print(disp.to_string(index=False))
