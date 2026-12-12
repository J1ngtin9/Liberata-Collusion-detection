#!/usr/bin/env python3
"""
Faceted efficiency dashboard with the same layout as the v2 Jaccard figure.

Inputs:
  - benchmark summary CSV with columns:
      k, eta, mean_sec_two_step, mean_sec_oqc

Mapping:
  - Liberata: mean_sec_two_step (solid blue)
  - OQC-Specialized: mean_sec_oqc (dashed red)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def _line_intersection_point(x: np.ndarray, y_a: np.ndarray, y_b: np.ndarray) -> tuple[float, float] | None:
    diff = y_a - y_b
    rising_crossings: list[float] = []
    any_crossings: list[float] = []
    for i in range(len(x) - 1):
        d0 = float(diff[i])
        d1 = float(diff[i + 1])
        if d0 * d1 < 0.0:
            x0, x1 = float(x[i]), float(x[i + 1])
            t = d0 / (d0 - d1)
            x_int = x0 + t * (x1 - x0)
            any_crossings.append(x_int)
            if d0 < 0.0 and d1 > 0.0:
                rising_crossings.append(x_int)
    if rising_crossings:
        x_int = float(max(rising_crossings))
        y_int = float(np.interp(x_int, x, y_a))
        return x_int, y_int
    if any_crossings:
        x_int = float(any_crossings[-1])
        y_int = float(np.interp(x_int, x, y_a))
        return x_int, y_int
    return None


def build_plot(summary_csv: Path, out_png: Path, *, title: str) -> None:
    df = pd.read_csv(summary_csv)
    required = {"k", "eta", "mean_sec_two_step", "mean_sec_oqc"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Summary CSV missing required columns: {sorted(missing)}")

    data = df[["k", "eta", "mean_sec_two_step", "mean_sec_oqc"]].copy()
    data["k"] = data["k"].astype(int)
    data["eta"] = data["eta"].astype(float)
    data = data.sort_values(["k", "eta"])

    # Match current v2 style: exclude k=2 panel for clean alignment.
    k_values = [k for k in sorted(data["k"].unique().tolist()) if k != 2]
    if not k_values:
        raise ValueError("No k values left to plot.")

    n = len(k_values)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    split_eta_default = 0.70

    panel_title_fs = 10.5
    axis_label_fs = 10.5
    tick_fs = 9.0
    annotation_fs = 8.0

    fig = plt.figure(figsize=(3.2 * ncols, 2.6 * nrows))
    gs = fig.add_gridspec(
        nrows=nrows,
        ncols=ncols + 1,
        width_ratios=[1, 1, 1, 1, 1, 1.25],
    )
    axes_arr = np.array([fig.add_subplot(gs[r, c]) for r in range(nrows) for c in range(ncols)])
    for idx, ax in enumerate(axes_arr):
        r, _ = divmod(idx, ncols)
        if r > 0:
            ax.sharex(axes_arr[0])
            ax.sharey(axes_arr[0])
    text_ax = fig.add_subplot(gs[:, ncols])
    text_ax.axis("off")

    y_max = float(np.nanmax(data[["mean_sec_two_step", "mean_sec_oqc"]].to_numpy()))
    y_max = max(y_max * 1.05, 0.1)

    intersections_by_k: list[tuple[int, float]] = []
    for idx, k in enumerate(k_values):
        ax = axes_arr[idx]
        sub = data[data["k"] == k].sort_values("eta")
        x = sub["eta"].to_numpy(dtype=float)
        y_lib = sub["mean_sec_two_step"].to_numpy(dtype=float)
        y_oqc = sub["mean_sec_oqc"].to_numpy(dtype=float)

        p = _line_intersection_point(x, y_lib, y_oqc)
        split_local = p[0] if p is not None else split_eta_default
        diff = y_lib - y_oqc
        if p is not None:
            left_color = "#f6dede"   # OQC-Specialized-favored (lower runtime)
            right_color = "#dbe9f6"  # Liberata-favored (lower runtime)
        elif np.all(diff <= 0.0):
            split_local = 1.0
            left_color = "#dbe9f6"
            right_color = "#dbe9f6"
        elif np.all(diff >= 0.0):
            split_local = 1.0
            left_color = "#f6dede"
            right_color = "#f6dede"
        else:
            left_color = "#f6dede"
            right_color = "#dbe9f6"

        ax.set_facecolor("#fafafa")
        ax.axvspan(0.0, split_local, color=left_color, alpha=0.25, zorder=0)
        ax.axvspan(split_local, 1.0, color=right_color, alpha=0.25, zorder=0)
        if p is not None:
            ax.axvline(split_local, color="black", linestyle=":", linewidth=1.2, alpha=0.7, zorder=1)

        ax.plot(
            x,
            y_lib,
            linestyle="-",
            marker="o",
            color="#1f77b4",
            linewidth=2.0,
            markersize=5,
            alpha=0.95,
            zorder=3,
        )
        ax.plot(
            x,
            y_oqc,
            linestyle="--",
            marker="o",
            color="#d62728",
            markersize=5,
            linewidth=1.6,
            alpha=0.8,
            zorder=3,
        )

        if p is not None:
            x_int, y_int = p
            ax.scatter([x_int], [y_int], s=20, color="black", alpha=0.8, zorder=4)
            ax.annotate(
                f"η={x_int:.2f}",
                (x_int, y_int),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=annotation_fs,
                color="#333333",
            )
            intersections_by_k.append((k, x_int))

        ax.set_title(f"k = {k}", fontsize=panel_title_fs, pad=5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, y_max)
        ax.tick_params(axis="both", labelsize=tick_fs)
        ax.grid(axis="y", which="major", color="#bfc6cf", alpha=0.3, linewidth=0.7)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)

    for idx in range(n, len(axes_arr)):
        axes_arr[idx].axis("off")

    for idx, ax in enumerate(axes_arr[:n]):
        r, c = divmod(idx, ncols)
        if r != nrows - 1:
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Bid Density (η)", fontsize=axis_label_fs)
        if c != 0:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("Runtime (seconds)\n(lower is better)", fontsize=axis_label_fs)

    model_handles = [
        Line2D([0], [0], color="#1f77b4", linestyle="-", linewidth=2.0, label="Liberata"),
        Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.6, label="OQC-Specialized"),
    ]
    regime_handles = [
        Patch(facecolor="#f6dede", edgecolor="none", alpha=0.25, label="OQC-Specialized-favored region"),
        Patch(facecolor="#dbe9f6", edgecolor="none", alpha=0.25, label="Liberata-favored region"),
    ]
    fig.legend(
        handles=model_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.972),
        fontsize=11,
        handlelength=2.0,
        columnspacing=2.0,
    )
    fig.legend(
        handles=regime_handles,
        title="Regime shading",
        title_fontsize=9.0,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.936),
        fontsize=9.3,
        handlelength=1.6,
        columnspacing=1.8,
    )

    fig.suptitle(title, fontsize=15, y=0.988)
    fig.subplots_adjust(top=0.80, wspace=0.25, hspace=0.35, left=0.06, right=0.98, bottom=0.08)

    insight_text = (
        "$\\bf{Interpretation}$\n"
        "- Liberata has consistently lower runtime.\n"
        "- OQC-Specialized runtime is substantially higher.\n"
        "- Runtime gap tends to grow for larger k."
    )
    fig.text(
        0.78,
        0.995,
        insight_text,
        ha="center",
        va="top",
        fontsize=10.2,
        linespacing=1.35,
        color="#2f2f2f",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#ffffff",
            "edgecolor": "#c9c9c9",
            "alpha": 0.95,
        },
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if intersections_by_k:
        k_arr = np.asarray([k for k, _ in intersections_by_k], dtype=float)
        eta_arr = np.asarray([e for _, e in intersections_by_k], dtype=float)
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.0))
        ax2.plot(k_arr, eta_arr, marker="o", color="#4c72b0", linewidth=1.8, markersize=5)
        ax2.set_xlabel("Collusion Ring Size (k)")
        ax2.set_ylabel("Transition Bid Density (η)")
        ax2.set_title("Efficiency Transition by Ring Size")
        ax2.set_ylim(0.0, 1.0)
        ax2.grid(axis="y", alpha=0.3)
        ax2.grid(axis="x", alpha=0.15)
        fig2.tight_layout()
        summary_out = out_png.with_name(f"{out_png.stem}_transition_summary{out_png.suffix}")
        fig2.savefig(summary_out, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot faceted efficiency dashboard (Liberata vs OQC-Specialized) over bid density.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/raw results/benchmark_oqc_vs_twostep_aamas_summary.csv"),
        help="Path to efficiency benchmark summary CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/efficiency_figures/aamas_liberata_vs_oqc_specialized_efficiency_by_bid_density_v1.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Efficiency vs Bid Density",
        help="Figure title.",
    )
    args = parser.parse_args()

    build_plot(summary_csv=args.summary_csv, out_png=args.out, title=args.title)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
