#!/usr/bin/env python3
"""Run the first three Liberata collusion structures using the existing detector.

Save this file inside liberata-simulations-main/collusion_detection/.
Then run: python3 run_first_three.py

Each arrow A -> B means reviewer A participates in the paper of author B.
The A/B/C/D author identities are synthetic labels for this experiment.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from aamas_data import (
    load_aamas_bid_matrix,
    thin_bid_matrix_to_density,
    build_sa_sp_sr_from_bids_and_ring,
)
from two_step_shares_collusion_ring import compute_detection_metrics


# ---------- Settings (you may change these later) ----------
SEEDS = [42, 43, 44, 45, 46]       # Five repeat runs per setting
BID_DENSITIES = [None, 0.60]       # None = original AAMAS, 0.60 = simulated 60%
STRENGTH = 1.0                    # 1.0 = fully insert the specified review links
REVIEWER_SHARE = 0.20             # Same total reviewer share as the original project

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "aamas_2021.csv"
OUTPUT = ROOT / "results" / "first_three_structures"
NAMES = "ABCD"

# ---------- The three structures from the Notion page ----------
# (reviewer, paper_author): (0, 1) means A reviews B's paper.
STRUCTURES = {
    "directed_cycle": [
        (0, 1), (1, 2), (2, 3), (3, 0),
    ],
    "dense_reciprocal_group": [
        (i, j) for i in range(4) for j in range(4) if i != j
    ],
    "overlapping_cycles": [
        (0, 1), (1, 2), (2, 3), (3, 0), (2, 1),
    ],
}


def check_structures():
    for name, edges in STRUCTURES.items():
        if len(edges) != len(set(edges)):
            raise ValueError(f"Repeated relationship in {name}")
        for reviewer, author in edges:
            if not (0 <= reviewer < 4 and 0 <= author < 4):
                raise ValueError(f"Invalid participant in {name}")
            if reviewer == author:
                raise ValueError(f"Self-review in {name}")
    assert len(STRUCTURES["directed_cycle"]) == 4
    assert len(STRUCTURES["dense_reciprocal_group"]) == 12
    assert len(STRUCTURES["overlapping_cycles"]) == 5


def read_conflicts(csv_file, n_papers, n_reviewers):
    """Use original AAMAS conflict flags when choosing synthetic locations."""
    df = pd.read_csv(csv_file)
    cols = {str(col).strip().lower(): col for col in df.columns}
    conflict = np.zeros((n_papers, n_reviewers), dtype=bool)
    if not {"bidder", "submission", "bid"}.issubset(cols):
        return conflict

    paper_ids = sorted(pd.to_numeric(df[cols["submission"]]).astype(int).unique())
    reviewer_ids = sorted(df[cols["bidder"]].astype(str).unique())
    if len(paper_ids) != n_papers or len(reviewer_ids) != n_reviewers:
        raise ValueError("AAMAS identifiers do not match the bidding matrix")
    paper_map = {pid: i for i, pid in enumerate(paper_ids)}
    reviewer_map = {rid: i for i, rid in enumerate(reviewer_ids)}

    rows = df[df[cols["bid"]].astype(str).str.lower().str.strip() == "conflict"]
    for _, row in rows.iterrows():
        p = paper_map[int(row[cols["submission"]])]
        r = reviewer_map[str(row[cols["bidder"]])]
        conflict[p, r] = True
    return conflict


def choose_four_participants(n_papers, n_reviewers, conflicts, seed):
    """Use the same four participants and papers for all three structures."""
    rng = np.random.default_rng(seed + 10000)
    for _ in range(5000):
        papers = rng.choice(n_papers, 4, replace=False)
        reviewers = rng.choice(n_reviewers, 4, replace=False)
        if not conflicts[np.ix_(papers, reviewers)].any():
            return papers, reviewers
    raise RuntimeError("Could not find four papers/reviewers without declared conflicts")


def insert_structure(original_sp, papers, reviewers, edges):
    """Modify only the four selected paper rows of the reviewer-share matrix SP."""
    changed = original_sp.copy()
    for author in range(4):
        group_reviewers = [rev for rev, paper_author in edges if paper_author == author]
        if not group_reviewers:
            continue
        new_row = np.zeros(original_sp.shape[1])
        new_row[reviewers[group_reviewers]] = REVIEWER_SHARE / len(group_reviewers)
        paper_index = int(papers[author])
        changed[paper_index] = (
            (1.0 - STRENGTH) * original_sp[paper_index]
            + STRENGTH * new_row
        )
    return changed


def run():
    check_structures()
    if not DATA.exists():
        raise FileNotFoundError(
            f"Could not find {DATA}. Put this Python file in the original "
            "project's collusion_detection folder."
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base_bids, n_papers, n_reviewers = load_aamas_bid_matrix(DATA)
    conflicts = read_conflicts(DATA, n_papers, n_reviewers)
    rows = []

    print(f"AAMAS data: {n_papers} papers; {n_reviewers} reviewers")
    print("Testing three structures with four members each (A, B, C, D).")
    print("All structures use the original Top-k Two-Step Shares detector.\n")

    for density in BID_DENSITIES:
        setting = "original_AAMAS" if density is None else f"simulated_{density:g}"
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            papers, reviewers = choose_four_participants(
                n_papers, n_reviewers, conflicts, seed
            )
            bids = (base_bids.copy() if density is None else
                    thin_bid_matrix_to_density(base_bids, density, rng))
            bids[conflicts] = 0

            # Construct the same normal reviewer-share background for every structure.
            _sa, base_sp, _sr = build_sa_sp_sr_from_bids_and_ring(
                bids, 4, seed=seed, ring_papers=papers,
                ring_reviewers=reviewers, ring_collusion_strength=0.0,
            )
            w_baseline = base_sp.T @ base_sp
            real_members = set(int(x) for x in reviewers)
            baseline = compute_detection_metrics(w_baseline, 4, real_members)

            for name, edges in STRUCTURES.items():
                sp = insert_structure(base_sp, papers, reviewers, edges)
                w = sp.T @ sp
                metric = compute_detection_metrics(w, 4, real_members)
                member_block = w[np.ix_(reviewers, reviewers)]
                internal_weight = float(np.triu(member_block, 1).sum())
                rows.append({
                    "background": setting,
                    "seed": seed,
                    "structure": name,
                    "people": 4,
                    "relationship_count": len(edges),
                    "members_found": metric["overlap_count"],
                    "jaccard": metric["jaccard"],
                    "baseline_jaccard": baseline["jaccard"],
                    "internal_co_review_weight": internal_weight,
                    "true_members": metric["true_colluders"],
                    "detected_members": metric["detected_colluders"],
                })

    df = pd.DataFrame(rows)
    summary = (df.groupby(["background", "structure", "people", "relationship_count"],
                          as_index=False, sort=False)
               .agg(runs=("seed", "count"),
                    average_members_found=("members_found", "mean"),
                    average_jaccard=("jaccard", "mean"),
                    average_baseline_jaccard=("baseline_jaccard", "mean"),
                    average_internal_weight=("internal_co_review_weight", "mean")))

    df.to_csv(OUTPUT / "individual_runs.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame([
        {"structure": name, "reviewer": NAMES[i], "paper_author": NAMES[j]}
        for name, edges in STRUCTURES.items() for i, j in edges
    ]).to_csv(OUTPUT / "planted_relationships.csv", index=False)

    print(summary[["background", "structure", "average_members_found",
                   "average_jaccard"]].round(3).to_string(index=False))
    print(f"\nFinished! Results saved in: {OUTPUT}")
    print("Open summary.csv first. Jaccard 0 means no members were recovered;")
    print("Jaccard 1 means all four were recovered.")
    print("These are synthetic participation patterns, not proven collusion cases.")


if __name__ == "__main__":
    run()
