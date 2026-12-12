#!/usr/bin/env python3
"""
Wall-clock comparison: **bipartite OQC** (upstream ``detection_eval.run_experiment``) vs
**two-step shares + top-k** (this repo’s AAMAS pipeline), over a grid of planted ring
size *k* and bid density *η*.

- **Two-step shares**: thin bids → ``build_sa_sp_sr_from_bids_and_ring`` →
  ``G2S`` → reviewer–reviewer block → ``compute_detection_metrics`` (top-*k* by row sum).
- **OQC**: upstream bipartite planting + ``oqc_local_bipartite`` (same as
  ``run_oqc_aamas_jaccard_heatmap.py``).

The generative models differ between the two methods; this script compares **runtime** only.

Requires a clone of ``peer-review-collusion-detection`` (``--repo`` or
``PEER_REVIEW_COLLUSION_ROOT``) and ``data/aamas_2021.csv``, ``aamas_authorship.npy``,
``aamas_text.npy`` for upstream ``load_data('aamas_sub3')``.

Example::

    python3 benchmark_oqc_vs_two_step_shares.py \\
      --aamas-csv data/aamas_2021.csv \\
      --repo \"$HOME/peer-review-collusion-detection\" \\
      --out-dir results \\
      --plot
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.random import default_rng

REPO_ROOT = Path(__file__).resolve().parent


def _load_detection_eval(upstream: Path):
    libs = upstream / "libs"
    scripts = upstream / "scripts"
    script_path = scripts / "detection_eval.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Not found: {script_path}")
    sys.path.insert(0, str(libs))
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("detection_eval", script_path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not load detection_eval")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _time_two_step_once(
    *,
    B0: np.ndarray,
    M: int,
    P: int,
    paper_author: np.ndarray | None,
    k: int,
    eta: float,
    seed: int,
) -> float:
    """Seconds for one full two-step-shares detection pass (AAMAS-style)."""
    from two_step_shares_collusion_ring import (
        _extract_pp_block_from_gs,
        build_two_step_shares_from_blocks,
        compute_detection_metrics,
    )
    from aamas_data import (
        build_sa_sp_sr_from_bids_and_ring,
        sample_ring_paper_and_reviewer_indices,
        thin_bid_matrix_to_density,
    )

    t0 = time.perf_counter()
    rng = default_rng(seed)
    B_eta = thin_bid_matrix_to_density(B0, eta, rng)
    gp, gr = sample_ring_paper_and_reviewer_indices(M, P, k, rng)
    true_c = {int(x) for x in gr.tolist()}
    SA, SP, SR = build_sa_sp_sr_from_bids_and_ring(
        B_eta,
        k,
        seed=seed,
        paper_author_idx=paper_author,
        ring_papers=gp,
        ring_reviewers=gr,
        ring_collusion_strength=float(eta),
    )
    G2S, _ = build_two_step_shares_from_blocks(SA, SP, SR)
    block = _extract_pp_block_from_gs(G2S, M, P)
    _ = compute_detection_metrics(block, k, true_c)
    return time.perf_counter() - t0


def _time_oqc_once(
    de,
    matrices: dict,
    *,
    k: int,
    eta: float,
    seed: int,
    method: str,
    graph_type: str,
) -> float:
    """Seconds for one bipartite ``run_experiment`` call (plant + OQC)."""
    rng_p = np.random.default_rng(seed)
    rng_i = np.random.default_rng(seed + 1_000_003)
    t0 = time.perf_counter()
    _ = de.run_experiment(
        matrices=matrices,
        k=k,
        gamma=eta,
        method=method,
        graph_type=graph_type,
        bipartite=True,
        num_trials=1,
        rng_plant=rng_p,
        rng_init=rng_i,
    )
    return time.perf_counter() - t0


def _plot_time_grids(
    summary: pd.DataFrame,
    outpath: Path,
    *,
    title_prefix: str,
) -> None:
    import matplotlib.pyplot as plt

    for col, label, fname in (
        ("mean_sec_two_step", "Two-step shares + top-k (s)", "two_step"),
        ("mean_sec_oqc", "OQC bipartite (s)", "oqc"),
    ):
        if col not in summary.columns:
            continue
        pivot = summary.pivot(index="eta", columns="k", values=col)
        eta_asc = sorted({float(x) for x in pivot.index})
        pivot = pivot.reindex(eta_asc)
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)

        fig, ax = plt.subplots(figsize=(12, 5))
        arr = np.log10(np.maximum(pivot.to_numpy(dtype=float), 1e-15))
        im = ax.imshow(arr, aspect="auto", cmap="YlOrRd", origin="upper")
        ax.set_xticks(np.arange(pivot.shape[1]))
        ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45, ha="right")
        ax.set_yticks(np.arange(pivot.shape[0]))
        ax.set_yticklabels([f"{float(r):g}" for r in pivot.index])
        ax.set_xlabel("number of reviewers (k)")
        ax.set_ylabel("bid density (η)")
        ax.set_title(f"{title_prefix}: log10 {label}")
        plt.colorbar(im, ax=ax, label="log10 seconds")
        plt.tight_layout()
        outpath.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(outpath.parent / f"{outpath.stem}_{fname}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # Ratio heatmap: >0 means two-step slower than OQC (two_step/oqc)
    if "mean_speedup_two_step_vs_oqc" in summary.columns:
        pivot = summary.pivot(index="eta", columns="k", values="mean_speedup_two_step_vs_oqc")
        eta_asc = sorted({float(x) for x in pivot.index})
        pivot = pivot.reindex(eta_asc)
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)
        fig, ax = plt.subplots(figsize=(12, 5))
        arr = pivot.to_numpy(dtype=float)
        vmax = float(np.nanmax(arr)) if np.isfinite(np.nanmax(arr)) else 1.0
        im = ax.imshow(
            arr, aspect="auto", cmap="RdBu_r", vmin=0.0, vmax=max(vmax, 1e-9), origin="upper"
        )
        ax.set_xticks(np.arange(pivot.shape[1]))
        ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45, ha="right")
        ax.set_yticks(np.arange(pivot.shape[0]))
        ax.set_yticklabels([f"{float(r):g}" for r in pivot.index])
        ax.set_xlabel("number of reviewers (k)")
        ax.set_ylabel("bid density (η)")
        ax.set_title(f"{title_prefix}: mean time ratio (two-step / OQC)")
        plt.colorbar(im, ax=ax, label="ratio")
        plt.tight_layout()
        plt.savefig(outpath.parent / f"{outpath.stem}_ratio_twostep_over_oqc.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    from run_oqc_specialized_aamas import ensure_aamas_datasets, resolve_upstream_root
    from two_step_shares_collusion_ring import _load_aamas_bid_base

    parser = argparse.ArgumentParser(
        description="Benchmark OQC (bipartite) vs two-step shares on AAMAS for varying k and η.",
    )
    parser.add_argument("--aamas-csv", type=str, default="data/aamas_2021.csv")
    parser.add_argument(
        "--authorship-npy",
        type=str,
        default="",
        help="Optional aamas_authorship.npy (must match two-step + upstream loaders)",
    )
    parser.add_argument("--repo", type=Path, default=None, help="Upstream clone root")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Directory with aamas files (copied to upstream datasets/)",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument(
        "--stem",
        type=str,
        default="benchmark_oqc_vs_twostep_aamas",
        help="Output CSV / plot filename stem",
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default="2,5,8,11,14,17,20,23,26,29,32",
    )
    parser.add_argument("--eta-values", type=str, default="0.2,0.4,0.6,0.8,1.0")
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated seeds (mean times over seeds)")
    parser.add_argument("--warmup", action="store_true", help="One untimed dry run before timing")
    parser.add_argument(
        "--method",
        default="oqc_local_bipartite",
        help="Upstream detection_eval -m (bipartite OQC)",
    )
    parser.add_argument("-g", "--graph-type", default="B")
    parser.add_argument("--plot", action="store_true", help="Save log10-time and ratio PNGs")
    args = parser.parse_args()

    csv_path = args.aamas_csv
    if not Path(csv_path).is_file():
        raise SystemExit(f"CSV not found: {csv_path}")

    upstream = resolve_upstream_root(args.repo)
    ensure_aamas_datasets(args.data_dir, upstream / "datasets")

    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    eta_values = [float(x.strip()) for x in args.eta_values.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    auth = args.authorship_npy.strip() or None
    B0, M, P, paper_author = _load_aamas_bid_base(
        csv_path, n_papers=None, n_reviewers=None, authorship_npy=auth
    )

    prev_cwd = os.getcwd()
    os.chdir(upstream)
    try:
        de = _load_detection_eval(upstream)
        data_dict = de.utils.load_data("aamas_sub3")
    finally:
        os.chdir(prev_cwd)
    B = data_dict["bid_matrix"]
    A = data_dict["author_matrix"]
    BA = de.utils.make_bid_auth(B=B, A=A)
    matrices = {"B": B, "A": A, "BA": BA, "COI": data_dict["coi_matrix"]}
    _, nrev = matrices["B"].shape

    if args.warmup and k_values and eta_values and seeds:
        k0, e0, s0 = k_values[0], eta_values[0], seeds[0]
        if 2 <= k0 <= nrev:
            _time_two_step_once(
                B0=B0,
                M=M,
                P=P,
                paper_author=paper_author,
                k=k0,
                eta=e0,
                seed=s0,
            )
            _time_oqc_once(
                de,
                matrices,
                k=k0,
                eta=e0,
                seed=s0,
                method=args.method,
                graph_type=args.graph_type,
            )

    rows = []
    for k in k_values:
        if k < 2 or k > nrev:
            print(f"[skip k={k}] need 2 <= k <= {nrev}", file=sys.stderr)
            continue
        for eta in eta_values:
            for seed in seeds:
                t2 = _time_two_step_once(
                    B0=B0,
                    M=M,
                    P=P,
                    paper_author=paper_author,
                    k=k,
                    eta=eta,
                    seed=seed,
                )
                t_oqc = _time_oqc_once(
                    de,
                    matrices,
                    k=k,
                    eta=eta,
                    seed=seed,
                    method=args.method,
                    graph_type=args.graph_type,
                )

                ratio = (t2 / t_oqc) if t_oqc > 0 else float("nan")
                rows.append(
                    {
                        "k": k,
                        "eta": eta,
                        "seed": seed,
                        "n_papers": M,
                        "n_reviewers": P,
                        "sec_two_step": t2,
                        "sec_oqc": t_oqc,
                        "speedup_two_step_vs_oqc": ratio,
                    }
                )
                print(
                    f"k={k} η={eta:.2f} seed={seed}  "
                    f"two_step={t2:.4f}s  oqc={t_oqc:.4f}s  ratio(two/oqc)={ratio:.3f}",
                    file=sys.stderr,
                )

    if not rows:
        raise SystemExit("No benchmark rows; check k-values and n_reviewers.")

    raw = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / f"{args.stem}_raw.csv"
    raw.to_csv(raw_path, index=False)

    summary = (
        raw.groupby(["k", "eta"], as_index=False)
        .agg(
            mean_sec_two_step=("sec_two_step", "mean"),
            std_sec_two_step=("sec_two_step", "std"),
            mean_sec_oqc=("sec_oqc", "mean"),
            std_sec_oqc=("sec_oqc", "std"),
            mean_speedup_two_step_vs_oqc=("speedup_two_step_vs_oqc", "mean"),
        )
        .sort_values(["eta", "k"], ascending=[False, True])
    )
    sum_path = args.out_dir / f"{args.stem}_summary.csv"
    summary.to_csv(sum_path, index=False)
    print("Saved:", raw_path, file=sys.stderr)
    print("Saved:", sum_path, file=sys.stderr)

    if args.plot:
        plot_base = args.out_dir / args.stem
        _plot_time_grids(summary, plot_base, title_prefix="AAMAS benchmark")
        print("Saved:", f"{plot_base}_two_step.png, …_oqc.png, …_ratio_twostep_over_oqc.png", file=sys.stderr)


if __name__ == "__main__":
    main()
