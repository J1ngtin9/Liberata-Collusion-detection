#!/usr/bin/env python3
"""
Jaccard heatmap (k × bid density η) in the same style as ``two_step_shares_collusion_ring``
``save_jaccard_k_eta_heatmap``, but using upstream **bipartite OQC** from
``peer-review-collusion-detection`` (``scripts/detection_eval.py``).

The paper’s bipartite detection experiments plant a ring on reviewers and set **bid density**
``γ`` among feasible bids (``plant_clique_bipartite``); that parameter is what the upstream
plot scripts label as **η** on bipartite heatmaps. We sweep the same ``(k, η)`` grid and
aggregate **Jaccard** between detected and planted reviewer sets (mean over seeds).

Requires a normal clone of the upstream repo (``--repo`` or ``PEER_REVIEW_COLLUSION_ROOT``)
and the usual ``data/aamas_*.`` files; see ``run_oqc_specialized_aamas.py``.

Default method: ``oqc_local_bipartite`` (fixed ``α = 1/3``). Adaptive OQC in upstream is
implemented for the **unipartite** graph; use ``run_oqc_specialized_aamas.py`` for that path.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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


def _jaccard_from_detection_df(df: pd.DataFrame) -> np.ndarray:
    """Per-trial Jaccard from detection_eval rows."""
    out = []
    for _, row in df.iterrows():
        tp = int(row["num_true_positive"])
        nd = int(row["num_detected"])
        pk = int(row["planted_k"])
        den = nd + pk - tp
        out.append(float(tp / den) if den > 0 else 0.0)
    return np.asarray(out, dtype=float)


def main() -> None:
    from run_oqc_specialized_aamas import ensure_aamas_datasets, resolve_upstream_root
    from two_step_shares_collusion_ring import save_jaccard_k_eta_heatmap

    parser = argparse.ArgumentParser(
        description="k×η Jaccard heatmap for bipartite OQC on AAMAS (upstream detection_eval).",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Root of peer-review-collusion-detection clone (else env PEER_REVIEW_COLLUSION_ROOT)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Directory with aamas_2021.csv, aamas_authorship.npy, aamas_text.npy",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Where to write CSVs and PNG (default: ./results)",
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default="2,5,8,11,14,17,20,23,26,29,32",
        help="Comma-separated k (planted ring size)",
    )
    parser.add_argument(
        "--eta-values",
        type=str,
        default="0.2,0.4,0.6,0.8,1.0",
        help="Comma-separated η (planted bid density in bipartite model)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated RNG seeds; one replicate per seed per (k,η). Empty → use --num-trials instead.",
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=10,
        help="Used only when --seeds is empty: trials per (k,η) with rng seeds 0/1 (upstream style).",
    )
    parser.add_argument(
        "--method",
        default="oqc_local_bipartite",
        help="Upstream -m name (bipartite OQC: oqc_local_bipartite)",
    )
    parser.add_argument(
        "--graph-type",
        "-g",
        default="B",
        help="B or BuA (passed to detection_eval; bipartite OQC uses reviewer–reviewer signal)",
    )
    parser.add_argument(
        "--title",
        default="Jaccard, AAMAS (OQC bipartite)",
        help="Heatmap title",
    )
    parser.add_argument(
        "--stem",
        default="aamas_oqc_bipartite",
        help="Output filename stem (aamas_oqc_bipartite_k_eta_sweep_*.csv / *_heatmap.png)",
    )
    args = parser.parse_args()

    upstream = resolve_upstream_root(args.repo)
    ensure_aamas_datasets(args.data_dir, upstream / "datasets")

    prev_cwd = os.getcwd()
    os.chdir(upstream)
    try:
        de = _load_detection_eval(upstream)
    except Exception as e:
        os.chdir(prev_cwd)
        raise RuntimeError(f"Failed to import upstream detection_eval: {e}") from e

    data_dict = de.utils.load_data("aamas_sub3")
    B = data_dict["bid_matrix"]
    A = data_dict["author_matrix"]
    BA = de.utils.make_bid_auth(B=B, A=A)
    matrices = {"B": B, "A": A, "BA": BA, "COI": data_dict["coi_matrix"]}

    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    eta_values = [float(x.strip()) for x in args.eta_values.split(",") if x.strip()]
    seeds_str = args.seeds.strip()
    seeds = [int(x.strip()) for x in seeds_str.split(",") if x.strip()] if seeds_str else []

    rows: list[dict] = []
    raw_rows: list[dict] = []
    _, nrev = matrices["B"].shape
    for k in k_values:
        if k > nrev or k < 2:
            print(f"[skip k={k}] need 2 <= k <= {nrev}", file=sys.stderr)
            continue
        for eta in eta_values:
            if seeds:
                jacs_pct = []
                for s in seeds:
                    rng_p = np.random.default_rng(s)
                    rng_i = np.random.default_rng(s + 1_000_003)
                    df = de.run_experiment(
                        matrices=matrices,
                        k=k,
                        gamma=eta,
                        method=args.method,
                        graph_type=args.graph_type,
                        bipartite=True,
                        num_trials=1,
                        rng_plant=rng_p,
                        rng_init=rng_i,
                    )
                    j = float(_jaccard_from_detection_df(df).mean())
                    jacs_pct.append(100.0 * j)
                    raw_rows.append(
                        {
                            "k": k,
                            "eta": float(eta),
                            "seed": s,
                            "jaccard_percent": 100.0 * j,
                        }
                    )
                    print(
                        f"[OQC bipartite k={k} η={eta:.2f} seed={s}] "
                        f"jaccard={100.0 * j:.2f}%",
                        file=sys.stderr,
                    )
                mean_pct = float(np.mean(jacs_pct))
            else:
                rng_p = np.random.default_rng(0)
                rng_i = np.random.default_rng(1)
                df = de.run_experiment(
                    matrices=matrices,
                    k=k,
                    gamma=eta,
                    method=args.method,
                    graph_type=args.graph_type,
                    bipartite=True,
                    num_trials=args.num_trials,
                    rng_plant=rng_p,
                    rng_init=rng_i,
                )
                jacs = _jaccard_from_detection_df(df)
                mean_pct = float(100.0 * jacs.mean())
                for t, jv in enumerate(jacs):
                    raw_rows.append(
                        {
                            "k": k,
                            "eta": float(eta),
                            "trial": t,
                            "jaccard_percent": 100.0 * float(jv),
                        }
                    )
                print(
                    f"[OQC bipartite k={k} η={eta:.2f} trials={args.num_trials}] "
                    f"jaccard={mean_pct:.2f}%",
                    file=sys.stderr,
                )

            rows.append(
                {
                    "k": k,
                    "eta": float(eta),
                    "jaccard_percent_mean": mean_pct,
                }
            )

    os.chdir(prev_cwd)

    if not rows:
        print("No grid points; check k-values vs n_reviewers.", file=sys.stderr)
        raise SystemExit(1)

    summary = pd.DataFrame(rows).sort_values(["eta", "k"], ascending=[False, True])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem
    sum_path = args.out_dir / f"{stem}_k_eta_sweep_summary.csv"
    raw_path = args.out_dir / f"{stem}_k_eta_sweep_raw.csv"
    summary.to_csv(sum_path, index=False)
    if raw_rows:
        pd.DataFrame(raw_rows).to_csv(raw_path, index=False)
        print("Saved:", raw_path, file=sys.stderr)
    heat_path = args.out_dir / f"{stem}_jaccard_k_eta_heatmap.png"
    save_jaccard_k_eta_heatmap(summary, str(heat_path), title=args.title)
    print("Saved:", sum_path, file=sys.stderr)
    print("Saved:", heat_path, file=sys.stderr)


if __name__ == "__main__":
    main()
