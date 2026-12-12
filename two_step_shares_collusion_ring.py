#!/usr/bin/env python3
"""
Two-Step Shares Graph for Collusion Ring Detection
==================================================

Plants a collusion ring where each person bids on (has reviewer shares on)
each other's papers, then builds the two-step shares graph G2S = GS.T @ GS and
checks whether the ring is visible as a dense cluster in the reviewer-reviewer block.

Ring definition:
  - K people: each is author of one paper and peer reviewer on the other K-1.
  - Person i has a paper (manuscript i); they do NOT review their own paper.
  - Person i has reviewer shares on manuscripts j for all j != i.
  - So the K reviewers co-occur on the same manuscripts, leading to high two-step
    weights among the ring.

Usage:
  python two_step_shares_collusion_ring.py                    # default: 5 ring, 12 nodes
  python two_step_shares_collusion_ring.py --ring-size 10 --n-nodes 100   # 10 malicious, 100 nodes

AAMAS (or any) bid edges CSV — columns ``paper``, ``reviewer`` [, ``weight``], 0-based indices::

  python3 two_step_shares_collusion_ring.py --aamas-csv data/aamas_2021.csv --ring-size 25 --eta 0.8
  python3 two_step_shares_collusion_ring.py --aamas-csv data/aamas_2021.csv \\
      --authorship-npy data/aamas_authorship.npy \\
      --k-values 2,5,8,11,14,17,20,23,26,29,32 --eta-values 0.2,0.4,0.6,0.8,1.0 --seeds 42,43,44

  # Legacy: ring fixed on indices 0..k-1 (often ~100%% Jaccard with the top-k row-sum detector):
  #   add --aamas-fixed-ring
"""

from __future__ import annotations
import argparse
import sys
import numpy as np
from numpy.random import default_rng
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SUITE_ROOT = _REPO_ROOT / "simulations_suite"
if _SUITE_ROOT.is_dir():
    _suite_path = str(_SUITE_ROOT)
    if _suite_path not in sys.path:
        sys.path.insert(0, _suite_path)

from simulations.visualization.jaccard_sweep_plots import save_jaccard_k_eta_heatmap
from sweep_results import print_summary_overview, save_raw_and_summary_csvs

from simulate_shares_gs import assemble_gs

from aamas_data import (
    build_sa_sp_sr_from_bids_and_ring,
    load_aamas_bid_matrix,
    load_paper_authorship_npy,
    sample_ring_paper_and_reviewer_indices,
    thin_bid_matrix_to_density,
)

# Defaults (small example)
DEFAULT_RING_SIZE = 5
DEFAULT_N_NODES = 12

# Share allocation for ring manuscripts: author 70%, reviewers 20%, replicators 10%
RING_AUTHOR_SHARE = 0.70
RING_REVIEWER_SHARE = 0.20
RING_REPLICATOR_SHARE = 0.10


def build_sa_sp_sr_with_ring(
    ring_size: int,
    n_manuscripts: int,
    n_authors: int,
    n_reviewers: int,
    n_replicators: int,
    seed: int = 42,
    gamma: float = 0.8,
    n_natural_communities: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build SA (M x A), SP (M x P), SR (M x R) with a planted collusion ring.

    Ring: manuscripts 0..ring_size-1, authors 0..ring_size-1, peer reviewers 0..ring_size-1.
    - Manuscript m is authored by author m (m in 0..ring_size-1).
    - Manuscript m has reviewer shares from reviewers p for all p in 0..ring_size-1, p != m.
    """
    rng = default_rng(seed)
    M, A, P, R = n_manuscripts, n_authors, n_reviewers, n_replicators
    reviewer_share_per_person = RING_REVIEWER_SHARE / max(1, ring_size - 1)

    SA = np.zeros((M, A), dtype=float)
    SP = np.zeros((M, P), dtype=float)
    SR = np.zeros((M, R), dtype=float)

    # ---- Ring manuscripts 0 .. ring_size-1 ----
    for m in range(ring_size):
        SA[m, m] = RING_AUTHOR_SHARE
        for p in range(ring_size):
            if p != m:
                SP[m, p] = reviewer_share_per_person
        r_rep = rng.integers(0, R)
        SR[m, r_rep] = RING_REPLICATOR_SHARE

    # ---- Background manuscripts ring_size .. M-1 ----
    # Build natural non-colluding communities among reviewers:
    # a manuscript mostly draws reviewers from one natural community with strength gamma.
    gamma = float(np.clip(gamma, 0.0, 1.0))
    n_natural_communities = max(1, min(n_natural_communities, P))
    reviewer_indices = np.arange(P)
    reviewer_groups = np.array_split(reviewer_indices, n_natural_communities)

    kA_max = min(5, A)
    kP_max = min(5, P)
    kR_max = min(3, R)
    for m in range(ring_size, M):
        kA = min(rng.integers(1, kA_max + 1), A)
        kP = min(rng.integers(1, kP_max + 1), P)
        kR = min(rng.integers(1, kR_max + 1), R)
        idxA = rng.choice(A, size=kA, replace=False)
        # Choose a target natural community for this manuscript.
        g_idx = int(rng.integers(0, n_natural_communities))
        grp = reviewer_groups[g_idx]
        # Bias reviewer selection to group with probability gamma.
        p_bias = np.full(P, (1.0 - gamma) / P, dtype=float)
        if len(grp) > 0:
            p_bias[grp] += gamma / len(grp)
        p_bias /= p_bias.sum()
        idxP = rng.choice(P, size=kP, replace=False, p=p_bias)
        idxR = rng.choice(R, size=kR, replace=False)
        shares_A = rng.dirichlet(np.ones(kA))
        shares_P = rng.dirichlet(np.ones(kP))
        shares_R = rng.dirichlet(np.ones(kR))
        total = shares_A.sum() + shares_P.sum() * 0.2 + shares_R.sum() * 0.1
        shares_A = shares_A / total * 0.7
        shares_P = shares_P / total * 0.2
        shares_R = shares_R / total * 0.1
        SA[m, idxA] = shares_A
        SP[m, idxP] = shares_P
        SR[m, idxR] = shares_R

    for m in range(M):
        row_sum = SA[m].sum() + SP[m].sum() + SR[m].sum()
        if row_sum > 0:
            SA[m] /= row_sum
            SP[m] /= row_sum
            SR[m] /= row_sum

    return SA, SP, SR


def build_two_step_shares_from_blocks(SA: np.ndarray, SP: np.ndarray, SR: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble GS and compute G2S = GS.T @ GS (dense)."""
    GS = assemble_gs(SA, SP, SR)
    G2S = GS.T @ GS
    return G2S, GS


def extract_reviewer_reviewer_block(
    G2S: np.ndarray,
    n_manuscripts: int,
    n_authors: int,
    n_reviewers: int,
) -> np.ndarray:
    """Extract the P-P block. Node order: [M | A | P | R]."""
    start = n_manuscripts + n_authors
    end = start + n_reviewers
    return G2S[start:end, start:end].copy()


def save_heatmap_full_g2s(
    G2S: np.ndarray,
    outpath: str,
    n_manuscripts: int,
    n_authors: int,
    n_reviewers: int,
    n_replicators: int,
    title: str | None = None,
):
    """Full two-step shares matrix heatmap with block lines [M | A | P | R]."""
    m, a, p, r = n_manuscripts, n_authors, n_reviewers, n_replicators
    cuts = [m, m + a, m + a + p, m + a + p + r]
    total = cuts[-1]
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    pos = G2S[G2S > 0]
    vmax = float(np.percentile(pos, 99)) if pos.size else 1.0
    im = ax.imshow(G2S + 1e-12, cmap='viridis', interpolation='nearest', aspect='auto',
                   norm=LogNorm(vmin=1e-12, vmax=vmax))
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Two-step share weight', rotation=90, va='center')
    for cut in cuts[:-1]:
        ax.axhline(cut - 0.5, color='white', lw=1)
        ax.axvline(cut - 0.5, color='white', lw=1)
    ax.set_xlim(-0.5, total - 0.5)
    ax.set_ylim(total - 0.5, -0.5)
    ax.set_title(title or f'G2_S (Two-Step Shares Graph) [M={m}, A={a}, P={p}, R={r}]')
    ax.set_xlabel(f"Nodes (M={m}, A={a}, P={p}, R={r})")
    ax.set_ylabel(f"Nodes (M={m}, A={a}, P={p}, R={r})")
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    plt.savefig(outpath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', outpath)


def plot_pp_block(
    block: np.ndarray,
    outpath: str,
    ring_size: int,
    ring_reviewer_indices: np.ndarray | None = None,
):
    """Heatmap of reviewer-reviewer two-step block; red box only for contiguous 0..k-1 ring."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    block_pos = block + 1e-12
    vmax = float(np.percentile(block_pos[block > 0], 99)) if (block > 0).any() else 1.0
    im = ax.imshow(block_pos, cmap='viridis', interpolation='nearest', aspect='auto',
                   norm=LogNorm(vmin=1e-12, vmax=vmax))
    plt.colorbar(im, ax=ax, label='Two-step weight (reviewer–reviewer)')
    show_box = ring_reviewer_indices is None or (
        ring_reviewer_indices.size == ring_size
        and np.array_equal(np.sort(ring_reviewer_indices), np.arange(ring_size))
    )
    if show_box:
        for d in [-0.5, ring_size - 0.5]:
            ax.axhline(d, color='red', lw=2)
            ax.axvline(d, color='red', lw=2)
    ax.set_xlabel('Reviewer index')
    ax.set_ylabel('Reviewer index')
    ax.set_title(
        f'Two-step shares (P–P block)\n'
        f"{'Red box = indices 0..k-1' if show_box else 'Random ring (no contiguous box)'} ({ring_size} reviewers)"
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', outpath)


def plot_ring_network(
    block: np.ndarray,
    outpath: str,
    ring_size: int,
    ring_reviewer_indices: np.ndarray | None = None,
):
    """Draw a network of reviewers; ring should form a dense clique."""
    try:
        import networkx as nx
    except ImportError:
        print('Skipping network plot (networkx not installed)')
        return
    G = nx.Graph()
    n = block.shape[0]
    if ring_reviewer_indices is None:
        ring_set = set(range(ring_size))
    else:
        ring_set = set(int(x) for x in np.asarray(ring_reviewer_indices).ravel())
    for i in range(n):
        G.add_node(i, in_ring=(i in ring_set))
    for i in range(n):
        for j in range(i + 1, n):
            w = block[i, j]
            if w > 1e-10:
                G.add_edge(i, j, weight=w)
    pos = nx.spring_layout(G, k=1.0, seed=42, weight='weight')
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ring_nodes = sorted(ring_set)
    other_nodes = [i for i in range(n) if i not in ring_set]
    nx.draw_networkx_nodes(G, pos, nodelist=ring_nodes, node_color='red', label=f'Ring ({ring_size})', ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=other_nodes, node_color='lightblue', label='Others', ax=ax)
    edges = list(G.edges())
    weights = [G[u][v]['weight'] for u, v in edges]
    scale = 50.0 / (max(weights) + 1e-12) if weights else 1.0
    nx.draw_networkx_edges(G, pos, width=[min(4, w * scale) for w in weights], alpha=0.6, ax=ax)
    # Only draw labels if not too many nodes
    if n <= 50:
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=6)
    ax.legend()
    ax.set_title(f'Reviewer–reviewer two-step graph (n={n}, ring={ring_size})')
    ax.axis('off')
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', outpath)


def print_ring_stats(
    block: np.ndarray,
    ring_size: int,
    ring_reviewer_idx: np.ndarray | None = None,
):
    """Print summary stats: ring vs non-ring two-step weights."""
    n = block.shape[0]
    if ring_reviewer_idx is None:
        idx = np.arange(ring_size, dtype=int)
    else:
        idx = np.asarray(ring_reviewer_idx, dtype=int).ravel()
        if idx.size != ring_size:
            raise ValueError("ring_reviewer_idx must have length ring_size")
    others = [j for j in range(n) if j not in set(idx.tolist())]
    within_ring = [block[i, j] for i in idx for j in idx if i < j]
    between = [block[i, j] for i in idx for j in others]
    outside = [block[i, j] for i in others for j in others if i < j]
    within_ring = np.array(within_ring)
    between = np.array(between)
    outside = np.array(outside)
    n_pairs_ring = ring_size * (ring_size - 1) // 2
    print('\n--- Two-step weights (reviewer–reviewer block) ---')
    print(f'Within ring ({n_pairs_ring} pairs): mean = {within_ring.mean():.6f}, min = {within_ring.min():.6f}, max = {within_ring.max():.6f}')
    if between.size:
        print(f'Ring–others: mean = {between.mean():.6f}, min = {between.min():.6f}, max = {between.max():.6f}')
    if outside.size:
        print(f'Outside ring: mean = {outside.mean():.6f}, min = {outside.min():.6f}, max = {outside.max():.6f}')
    print('\n=> Ring should have clearly higher within-ring weights than ring–others or outside.')


def compute_detection_metrics(
    block: np.ndarray,
    ring_size: int,
    true_colluders: set[int] | None = None,
) -> dict:
    """
    Compute overlap/Jaccard/precision/recall using a simple detector:
    pick top-k reviewers by total two-step connectivity (excluding diagonal).

    If ``true_colluders`` is ``None``, ground truth is ``{0, ..., ring_size-1}``
    (synthetic contiguous ring). For AAMAS with random placement, pass the set of
    planted reviewer indices so Jaccard is meaningful.
    """
    k = ring_size
    if true_colluders is None:
        tc = set(range(k))
    else:
        tc = set(true_colluders)
        if len(tc) != k:
            raise ValueError(
                f"true_colluders must have size ring_size={k}, got {len(tc)}"
            )
    scores = block.sum(axis=1) - np.diag(block)
    detected = set(np.argsort(scores)[-k:])

    tp = len(detected & tc)
    num_detected = len(detected)
    union_size = len(detected | tc)
    precision = tp / num_detected if num_detected > 0 else 0.0
    recall = tp / k if k > 0 else 0.0
    jaccard = tp / union_size if union_size > 0 else 0.0

    overlap_percent = 100.0 * tp / k if k > 0 else 0.0
    jaccard_percent = 100.0 * jaccard
    return {
        "ring_size": k,
        "num_detected": num_detected,
        "num_true_positive": tp,
        "overlap_count": tp,
        "overlap_percent": overlap_percent,
        "union_size": union_size,
        "jaccard": jaccard,
        "jaccard_percent": jaccard_percent,
        "precision": precision,
        "recall": recall,
        "detected_colluders": ",".join(map(str, sorted(detected))),
        "true_colluders": ",".join(map(str, sorted(tc))),
    }


def append_detection_metric_row(
    rows: list[dict],
    block: np.ndarray,
    ring_size: int,
    *,
    true_colluders: set[int] | None = None,
    **meta,
) -> dict:
    """Run ``compute_detection_metrics``, merge sweep metadata, append to ``rows``."""
    m = compute_detection_metrics(block, ring_size, true_colluders)
    m.update(meta)
    rows.append(m)
    return m


def run(
    ring_size: int,
    n_nodes: int,
    seed: int = 42,
    out_dir: str = 'results',
    gamma: float = 0.8,
    n_natural_communities: int = 4,
):
    """Build ring, G2S, and save full heatmap, P-P heatmap, and network."""
    n_manuscripts = n_authors = n_reviewers = n_replicators = n_nodes
    prefix = f'{out_dir}/collusion_ring_n{n_nodes}_k{ring_size}'

    print(
        f'Building shares with planted {ring_size}-person collusion ring '
        f'({n_nodes} nodes), gamma={gamma:.2f}, natural_communities={n_natural_communities}...'
    )
    SA, SP, SR = build_sa_sp_sr_with_ring(
        ring_size, n_manuscripts, n_authors, n_reviewers, n_replicators,
        seed=seed, gamma=gamma, n_natural_communities=n_natural_communities
    )
    G2S, GS = build_two_step_shares_from_blocks(SA, SP, SR)
    block = extract_reviewer_reviewer_block(G2S, n_manuscripts, n_authors, n_reviewers)
    print_ring_stats(block, ring_size)
    metrics = compute_detection_metrics(block, ring_size)
    print('\n--- Detection overlap metrics ---')
    print(f"Detected colluders: [{metrics['detected_colluders']}]")
    print(f"True colluders:     [{metrics['true_colluders']}]")
    print(f"Overlap (TP):       {metrics['overlap_count']}/{ring_size}")
    print(f"Overlap %:          {metrics['overlap_percent']:.2f}%")
    print(f"Jaccard:            {metrics['jaccard']:.4f}")
    print(f"Jaccard %:          {metrics['jaccard_percent']:.2f}%")
    print(f"Precision:          {metrics['precision']:.4f}")
    print(f"Recall:             {metrics['recall']:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    save_heatmap_full_g2s(
        G2S,
        f'{prefix}_G2S_full_heatmap.png',
        n_manuscripts, n_authors, n_reviewers, n_replicators,
        title=f'G2_S (Two-Step Shares Graph) n={n_nodes}, collusion ring k={ring_size}',
    )
    plot_pp_block(block, f'{prefix}_G2S_PP_heatmap.png', ring_size)
    plot_ring_network(block, f'{prefix}_G2S_network.png', ring_size)
    metrics["gamma"] = float(gamma)
    metrics["n_nodes"] = int(n_nodes)
    metrics["n_natural_communities"] = int(n_natural_communities)
    metrics_path = f'{prefix}_g{gamma:.2f}_detection_metrics.csv'
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print('Saved:', metrics_path)
    print(f'\nDone. Outputs: {prefix}_G2S_full_heatmap.png, _PP_heatmap.png, _G2S_network.png')


def run_gamma_sweep(
    ring_size: int,
    n_nodes: int,
    gammas: list[float],
    seeds: list[int],
    n_natural_communities: int,
    out_dir: str = 'results',
):
    """Run multiple trials over gamma values and save summary CSV."""
    rows = []
    for g in gammas:
        for s in seeds:
            n_manuscripts = n_authors = n_reviewers = n_replicators = n_nodes
            SA, SP, SR = build_sa_sp_sr_with_ring(
                ring_size, n_manuscripts, n_authors, n_reviewers, n_replicators,
                seed=s, gamma=g, n_natural_communities=n_natural_communities
            )
            G2S, _ = build_two_step_shares_from_blocks(SA, SP, SR)
            block = extract_reviewer_reviewer_block(G2S, n_manuscripts, n_authors, n_reviewers)
            m = append_detection_metric_row(
                rows,
                block,
                ring_size,
                gamma=float(g),
                seed=int(s),
                n_nodes=int(n_nodes),
                n_natural_communities=int(n_natural_communities),
            )
            print(
                f"[gamma={g:.2f}, seed={s}] overlap={m['overlap_percent']:.2f}% "
                f"jaccard={m['jaccard_percent']:.2f}%"
            )
    df = pd.DataFrame(rows)
    summary = (
        df.groupby("gamma", as_index=False)
        .agg(
            overlap_percent_mean=("overlap_percent", "mean"),
            jaccard_percent_mean=("jaccard_percent", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
        )
        .sort_values("gamma", ascending=False)
    )
    os.makedirs(out_dir, exist_ok=True)
    raw_path = f"{out_dir}/collusion_ring_n{n_nodes}_k{ring_size}_gamma_sweep_raw.csv"
    sum_path = f"{out_dir}/collusion_ring_n{n_nodes}_k{ring_size}_gamma_sweep_summary.csv"
    save_raw_and_summary_csvs(df, summary, raw_path, sum_path)
    print_summary_overview("\nGamma sweep summary:", summary)


def _load_aamas_bid_base(
    csv_path: str,
    n_papers: int | None,
    n_reviewers: int | None,
    authorship_npy: str | None,
) -> tuple[np.ndarray, int, int, np.ndarray | None]:
    """
    Load experiment inputs from AAMAS-style bid data (not a raw ``read_csv`` dump).

    Returns a dense nonnegative bid matrix ``B0`` (shape M×P), dimensions ``M``, ``P``,
    and optionally ``paper_author`` --- per-paper author column indices aligned with the
    sorted-submission order used in the bid export. Optional ``n_papers`` / ``n_reviewers``
    truncate or fix shape for smaller runs.
    """
    B0, M, P = load_aamas_bid_matrix(
        csv_path, n_papers=n_papers, n_reviewers=n_reviewers
    )
    paper_author = None
    if authorship_npy and str(authorship_npy).strip():
        paper_author = load_paper_authorship_npy(authorship_npy.strip(), M)
    return B0, M, P, paper_author


def _extract_pp_block_from_gs(G2S: np.ndarray, n_manuscripts: int, n_reviewers: int) -> np.ndarray:
    """P–P block when GS was built with A = n_manuscripts (diagonal authors) and R = n_reviewers."""
    n_authors = n_manuscripts
    return extract_reviewer_reviewer_block(G2S, n_manuscripts, n_authors, n_reviewers)


def run_aamas(
    csv_path: str,
    ring_size: int,
    eta: float,
    seed: int = 42,
    out_dir: str = "results",
    n_papers: int | None = None,
    n_reviewers: int | None = None,
    authorship_npy: str | None = None,
    *,
    random_ring_placement: bool = True,
) -> dict:
    """
    Load AAMAS-style bid edges, thin to bid density ``eta``, plant a ring of size ``ring_size``,
    build G2_S, and report detection metrics (same top-k detector as the synthetic pipeline).

    By default the ring is placed on random distinct papers/reviewers so ground truth is not
    always the top-k row-sum reviewers (which would trivialize Jaccard).
    """
    B0, M, P, paper_author = _load_aamas_bid_base(
        csv_path, n_papers, n_reviewers, authorship_npy
    )
    rng = default_rng(seed)
    B_eta = thin_bid_matrix_to_density(B0, eta, rng)
    if random_ring_placement:
        gp, gr = sample_ring_paper_and_reviewer_indices(M, P, ring_size, rng)
        true_c: set[int] | None = {int(x) for x in gr.tolist()}
        ring_rev_for_plots = gr
    else:
        gp = gr = None
        true_c = None
        ring_rev_for_plots = None
    SA, SP, SR = build_sa_sp_sr_from_bids_and_ring(
        B_eta,
        ring_size,
        seed=seed,
        paper_author_idx=paper_author,
        ring_papers=gp,
        ring_reviewers=gr,
        ring_collusion_strength=float(eta),
    )
    G2S, _ = build_two_step_shares_from_blocks(SA, SP, SR)
    block = _extract_pp_block_from_gs(G2S, M, P)
    print_ring_stats(block, ring_size, ring_rev_for_plots)
    metrics = compute_detection_metrics(block, ring_size, true_c)
    print("\n--- Detection overlap metrics (AAMAS bids) ---")
    print(f"Detected colluders: [{metrics['detected_colluders']}]")
    print(f"True colluders:     [{metrics['true_colluders']}]")
    print(f"Overlap (TP):       {metrics['overlap_count']}/{ring_size}")
    print(f"Jaccard %:          {metrics['jaccard_percent']:.2f}%")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"aamas_{Path(csv_path).stem}_n{M}_P{P}_k{ring_size}_e{eta:.2f}"
    prefix = f"{out_dir}/{tag}"
    save_heatmap_full_g2s(
        G2S,
        f"{prefix}_G2S_full_heatmap.png",
        M,
        M,
        P,
        P,
        title=f"G2_S (AAMAS bids) M={M}, P={P}, k={ring_size}, eta={eta:.2f}",
    )
    plot_pp_block(
        block, f"{prefix}_G2S_PP_heatmap.png", ring_size, ring_rev_for_plots
    )
    plot_ring_network(
        block, f"{prefix}_G2S_network.png", ring_size, ring_rev_for_plots
    )
    metrics["random_ring_placement"] = bool(random_ring_placement)
    if random_ring_placement and gp is not None and gr is not None:
        metrics["ring_papers"] = ",".join(map(str, gp.tolist()))
        metrics["ring_reviewers"] = ",".join(map(str, gr.tolist()))
    else:
        metrics["ring_papers"] = ""
        metrics["ring_reviewers"] = ""
    metrics["eta"] = float(eta)
    metrics["n_papers"] = int(M)
    metrics["n_reviewers"] = int(P)
    pd.DataFrame([metrics]).to_csv(f"{prefix}_detection_metrics.csv", index=False)
    print("Saved:", f"{prefix}_detection_metrics.csv")
    return metrics


def run_k_eta_grid_aamas(
    csv_path: str,
    k_values: list[int],
    eta_values: list[float],
    seeds: list[int],
    out_dir: str = "results",
    n_papers: int | None = None,
    n_reviewers: int | None = None,
    authorship_npy: str | None = None,
    save_heatmap: bool = True,
    *,
    random_ring_placement: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sweep planted ring size *k* and bid density *eta* on a fixed loaded bid graph.

    Produces CSVs and optionally a heatmap of mean Jaccard (over seeds) vs *k* and *eta*.
    Random ring placement (default) avoids trivial ~100% Jaccard from aligning the ring with
    reviewers 0..k-1, which matches the top-k row-sum detector.

    Ring reviewer shares on planted papers are mixed with bid-following shares using the
    same ``η`` as bid thinning (see ``aamas_data.build_sa_sp_sr_from_bids_and_ring``), so
    low η weakens the clique signal in G2S.
    """
    B0, M, P, paper_author = _load_aamas_bid_base(
        csv_path, n_papers, n_reviewers, authorship_npy
    )
    rows = []
    for k in k_values:
        if k > min(M, P):
            print(f"[skip k={k}] larger than min(M,P)={min(M, P)}")
            continue
        for eta in eta_values:
            for s in seeds:
                rng = default_rng(s)
                B_eta = thin_bid_matrix_to_density(B0, eta, rng)
                if random_ring_placement:
                    gp, gr = sample_ring_paper_and_reviewer_indices(M, P, k, rng)
                    true_c: set[int] | None = {int(x) for x in gr.tolist()}
                else:
                    gp = gr = None
                    true_c = None
                SA, SP, SR = build_sa_sp_sr_from_bids_and_ring(
                    B_eta,
                    k,
                    seed=s,
                    paper_author_idx=paper_author,
                    ring_papers=gp,
                    ring_reviewers=gr,
                    ring_collusion_strength=float(eta),
                )
                G2S, _ = build_two_step_shares_from_blocks(SA, SP, SR)
                block = _extract_pp_block_from_gs(G2S, M, P)
                if random_ring_placement and gp is not None and gr is not None:
                    rp = ",".join(map(str, gp.tolist()))
                    rr = ",".join(map(str, gr.tolist()))
                else:
                    rp = rr = ""
                m = append_detection_metric_row(
                    rows,
                    block,
                    k,
                    true_colluders=true_c,
                    random_ring_placement=bool(random_ring_placement),
                    ring_papers=rp,
                    ring_reviewers=rr,
                    eta=float(eta),
                    seed=int(s),
                    k=int(k),
                    n_papers=int(M),
                    n_reviewers=int(P),
                )
                print(
                    f"[AAMAS k={k}, eta={eta:.2f}, seed={s}] "
                    f"jaccard={m['jaccard_percent']:.2f}%"
                )

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["k", "eta"], as_index=False)
        .agg(
            jaccard_percent_mean=("jaccard_percent", "mean"),
            overlap_percent_mean=("overlap_percent", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
        )
        .sort_values(["eta", "k"], ascending=[False, True])
    )

    os.makedirs(out_dir, exist_ok=True)
    stem = Path(csv_path).stem
    raw_path = f"{out_dir}/aamas_{stem}_k_eta_sweep_raw.csv"
    sum_path = f"{out_dir}/aamas_{stem}_k_eta_sweep_summary.csv"
    save_raw_and_summary_csvs(df, summary, raw_path, sum_path)

    if save_heatmap and not summary.empty:
        heat_path = f"{out_dir}/aamas_{stem}_jaccard_k_eta_heatmap.png"
        save_jaccard_k_eta_heatmap(summary, heat_path, title="Jaccard, AAMAS")
        print("Saved:", heat_path)

    return df, summary


def save_jaccard_k_eta_heatmap(
    summary: pd.DataFrame,
    outpath: str,
    *,
    title: str = "Jaccard, AAMAS",
) -> None:
    """Heatmap: x = k (ring size), y = eta (bid density), color = mean Jaccard in [0, 1]."""
    pivot = summary.pivot(index="eta", columns="k", values="jaccard_percent_mean")
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)
    # Top row = lowest η (e.g. 0.2), bottom = highest (e.g. 1.0); imshow origin is upper.
    eta_asc = sorted({float(x) for x in pivot.index})
    pivot = pivot.reindex(eta_asc)

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    arr_pct = pivot.to_numpy(dtype=float)
    arr = arr_pct / 100.0
    im = ax.imshow(
        arr, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, origin="upper"
    )
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Jaccard similarity", rotation=90, va="center")

    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels([f"{float(r):g}" for r in pivot.index])

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = arr[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.5 else "black",
                    fontsize=7,
                )

    ax.set_xlabel("number of reviewers (k)")
    ax.set_ylabel("bid density (η)")
    ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    plt.savefig(outpath, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_k_gamma_grid_sweep(
    k_values: list[int],
    n_nodes: int,
    gammas: list[float],
    seeds: list[int],
    n_natural_communities: int,
    out_dir: str = "results",
) -> None:
    """
    Sweep over both planted ring size (k) and natural-community concentration (gamma).

    Produces raw rows for each (k, gamma, seed) combination and a summary averaged over seeds
    for each (k, gamma).
    """
    rows = []
    for k in k_values:
        for g in gammas:
            for s in seeds:
                n_manuscripts = n_authors = n_reviewers = n_replicators = n_nodes
                SA, SP, SR = build_sa_sp_sr_with_ring(
                    k,
                    n_manuscripts,
                    n_authors,
                    n_reviewers,
                    n_replicators,
                    seed=s,
                    gamma=g,
                    n_natural_communities=n_natural_communities,
                )
                G2S, _ = build_two_step_shares_from_blocks(SA, SP, SR)
                block = extract_reviewer_reviewer_block(G2S, n_manuscripts, n_authors, n_reviewers)
                m = append_detection_metric_row(
                    rows,
                    block,
                    k,
                    gamma=float(g),
                    seed=int(s),
                    k=int(k),
                    n_nodes=int(n_nodes),
                    n_natural_communities=int(n_natural_communities),
                )
                print(
                    f"[k={k}, gamma={g:.2f}, seed={s}] "
                    f"overlap={m['overlap_percent']:.2f}% jaccard={m['jaccard_percent']:.2f}%"
                )

    df = pd.DataFrame(rows)
    # Derive summary (mean over seeds)
    summary = (
        df.groupby(["k", "gamma"], as_index=False)
        .agg(
            overlap_percent_mean=("overlap_percent", "mean"),
            jaccard_percent_mean=("jaccard_percent", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
        )
        .sort_values(["gamma", "k"], ascending=[False, True])
    )

    os.makedirs(out_dir, exist_ok=True)
    k_list_str = "-".join(map(str, k_values))
    gamma_list_str = "-".join(map(str, gammas))
    raw_path = f"{out_dir}/collusion_ring_grid_n{n_nodes}_k{len(k_values)}_gamma{len(gammas)}_raw.csv"
    sum_path = f"{out_dir}/collusion_ring_grid_n{n_nodes}_k{len(k_values)}_gamma{len(gammas)}_summary.csv"
    save_raw_and_summary_csvs(df, summary, raw_path, sum_path)
    print_summary_overview("\nGrid summary (first 25 rows):", summary, max_rows=25)


def main():
    parser = argparse.ArgumentParser(description='Two-step shares graph with planted collusion ring')
    parser.add_argument('--ring-size', '-k', type=int, default=DEFAULT_RING_SIZE,
                        help=f'Number of malicious colluders (default: {DEFAULT_RING_SIZE})')
    parser.add_argument('--n-nodes', '-n', type=int, default=DEFAULT_N_NODES,
                        help=f'Number of nodes per role M=A=P=R (default: {DEFAULT_N_NODES})')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--gamma', type=float, default=0.8,
                        help='Natural-community concentration in background (0..1), e.g. 0.8')
    parser.add_argument('--natural-communities', type=int, default=4,
                        help='Number of natural non-colluding reviewer communities')
    parser.add_argument('--gamma-values', type=str, default='',
                        help='Comma-separated gamma values for sweep (e.g. "0.2,0.5,0.8,1.0")')
    parser.add_argument('--k-values', type=str, default='',
                        help='Comma-separated k (ring-size) values for grid sweep (e.g. "2,5,8,11,...,32")')
    parser.add_argument('--seeds', type=str, default='42',
                        help='Comma-separated seeds for gamma sweep (e.g. "42,43,44")')
    parser.add_argument('--out-dir', type=str, default='results', help='Output directory')
    parser.add_argument(
        '--aamas-csv',
        type=str,
        default='',
        help='Bid edge list CSV: paper,reviewer[,weight] (0-based). Enables AAMAS / real-bid pipeline.',
    )
    parser.add_argument(
        '--n-papers',
        type=int,
        default=None,
        help='Number of papers M (default: infer from CSV max paper index + 1)',
    )
    parser.add_argument(
        '--n-reviewers',
        type=int,
        default=None,
        help='Number of reviewers P (default: infer from CSV max reviewer index + 1)',
    )
    parser.add_argument(
        '--eta',
        type=float,
        default=1.0,
        help='Target bid density in [0,1]: fraction of M×P cells that are positive after thinning (AAMAS mode)',
    )
    parser.add_argument(
        '--eta-values',
        type=str,
        default='',
        help='Comma-separated η values for --aamas-csv grid (use with --k-values for Jaccard heatmap)',
    )
    parser.add_argument(
        '--no-jaccard-heatmap',
        action='store_true',
        help='With AAMAS k×η grid, skip saving the PNG heatmap',
    )
    parser.add_argument(
        '--authorship-npy',
        type=str,
        default='',
        help='Optional (M,) int author column index per paper, same order as sorted submissions in bids CSV',
    )
    parser.add_argument(
        '--aamas-fixed-ring',
        action='store_true',
        help='AAMAS: plant ring on papers/reviewers 0..k-1 (often yields ~100%% Jaccard with the top-k detector). Default: random placement.',
    )
    args = parser.parse_args()

    if args.aamas_csv.strip():
        csv_path = args.aamas_csv.strip()
        if not os.path.isfile(csv_path):
            raise SystemExit(f"AAMAS CSV not found: {csv_path}")
        if args.eta_values.strip() and args.k_values.strip():
            etas = [float(x.strip()) for x in args.eta_values.split(',') if x.strip()]
            kvals = [int(x.strip()) for x in args.k_values.split(',') if x.strip()]
            seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
            run_k_eta_grid_aamas(
                csv_path,
                k_values=kvals,
                eta_values=etas,
                seeds=seeds,
                out_dir=args.out_dir,
                n_papers=args.n_papers,
                n_reviewers=args.n_reviewers,
                authorship_npy=args.authorship_npy.strip() or None,
                save_heatmap=not args.no_jaccard_heatmap,
                random_ring_placement=not args.aamas_fixed_ring,
            )
        elif args.eta_values.strip():
            etas = [float(x.strip()) for x in args.eta_values.split(',') if x.strip()]
            seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
            B0, M, P, paper_author = _load_aamas_bid_base(
                csv_path,
                args.n_papers,
                args.n_reviewers,
                args.authorship_npy.strip() or None,
            )
            rows = []
            for eta in etas:
                for s in seeds:
                    rng = default_rng(s)
                    B_eta = thin_bid_matrix_to_density(B0, eta, rng)
                    k0 = args.ring_size
                    if args.aamas_fixed_ring:
                        gp = gr = None
                        tc = None
                    else:
                        gp, gr = sample_ring_paper_and_reviewer_indices(M, P, k0, rng)
                        tc = {int(x) for x in gr.tolist()}
                    SA, SP, SR = build_sa_sp_sr_from_bids_and_ring(
                        B_eta,
                        k0,
                        seed=s,
                        paper_author_idx=paper_author,
                        ring_papers=gp,
                        ring_reviewers=gr,
                        ring_collusion_strength=float(eta),
                    )
                    G2S, _ = build_two_step_shares_from_blocks(SA, SP, SR)
                    block = _extract_pp_block_from_gs(G2S, M, P)
                    if not args.aamas_fixed_ring and gp is not None and gr is not None:
                        rp = ",".join(map(str, gp.tolist()))
                        rr = ",".join(map(str, gr.tolist()))
                    else:
                        rp = rr = ""
                    m = append_detection_metric_row(
                        rows,
                        block,
                        k0,
                        true_colluders=tc,
                        random_ring_placement=not args.aamas_fixed_ring,
                        ring_papers=rp,
                        ring_reviewers=rr,
                        eta=float(eta),
                        seed=int(s),
                    )
                    print(
                        f"[AAMAS eta={eta:.2f}, seed={s}] jaccard={m['jaccard_percent']:.2f}%"
                    )
            df = pd.DataFrame(rows)
            os.makedirs(args.out_dir, exist_ok=True)
            p = f"{args.out_dir}/aamas_{Path(csv_path).stem}_eta_sweep_k{args.ring_size}.csv"
            df.to_csv(p, index=False)
            print("Saved:", p)
        else:
            run_aamas(
                csv_path,
                ring_size=args.ring_size,
                eta=args.eta,
                seed=args.seed,
                out_dir=args.out_dir,
                n_papers=args.n_papers,
                n_reviewers=args.n_reviewers,
                authorship_npy=args.authorship_npy.strip() or None,
                random_ring_placement=not args.aamas_fixed_ring,
            )
        return

    if args.gamma_values.strip() and args.k_values.strip():
        gammas = [float(x.strip()) for x in args.gamma_values.split(',') if x.strip()]
        k_values = [int(x.strip()) for x in args.k_values.split(',') if x.strip()]
        seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        run_k_gamma_grid_sweep(
            k_values=k_values,
            n_nodes=args.n_nodes,
            gammas=gammas,
            seeds=seeds,
            n_natural_communities=args.natural_communities,
            out_dir=args.out_dir,
        )
    elif args.gamma_values.strip():
        gammas = [float(x.strip()) for x in args.gamma_values.split(',') if x.strip()]
        seeds = [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        run_gamma_sweep(
            ring_size=args.ring_size,
            n_nodes=args.n_nodes,
            gammas=gammas,
            seeds=seeds,
            n_natural_communities=args.natural_communities,
            out_dir=args.out_dir,
        )
    else:
        run(
            ring_size=args.ring_size,
            n_nodes=args.n_nodes,
            seed=args.seed,
            out_dir=args.out_dir,
            gamma=args.gamma,
            n_natural_communities=args.natural_communities,
        )


if __name__ == '__main__':
    main()
