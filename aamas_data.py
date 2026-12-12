"""
Load AAMAS-style bidding data and build manuscript–reviewer bid matrices.

Expected CSV (header optional): paper,reviewer[,weight]
  - 0-based integer indices for paper and reviewer columns.
  - weight defaults to 1.0 if omitted.

You can export edges from PrefLib AAMAS bidding (.cat) or any tool; this module
only needs the edge list. Shapes (n_papers, n_reviewers) are inferred from max
indices unless overridden.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.random import default_rng


def load_bid_edges_csv(
    path: str | Path,
    *,
    n_papers: int | None = None,
    n_reviewers: int | None = None,
    paper_col: str = "paper",
    reviewer_col: str = "reviewer",
    weight_col: str | None = "weight",
) -> tuple[np.ndarray, int, int]:
    """Load (paper, reviewer[, weight]) rows; return dense nonnegative bid matrix B (M x P)."""
    path = Path(path)
    df0 = pd.read_csv(path, nrows=0)
    header_join = " ".join(str(c).lower() for c in df0.columns)
    if paper_col.lower() in header_join or reviewer_col.lower() in header_join:
        df = pd.read_csv(path)
    else:
        peek = pd.read_csv(path, header=None, nrows=1)
        ncol = peek.shape[1]
        if ncol == 2:
            df = pd.read_csv(path, header=None, names=[paper_col, reviewer_col])
        elif ncol >= 3 and weight_col:
            df = pd.read_csv(path, header=None, names=[paper_col, reviewer_col, weight_col])
        else:
            df = pd.read_csv(path, header=None, names=[paper_col, reviewer_col])
    cols = {c.lower(): c for c in df.columns}
    pc = cols.get(paper_col.lower(), paper_col)
    rc = cols.get(reviewer_col.lower(), reviewer_col)
    papers = df[pc].astype(np.int64).to_numpy()
    reviewers = df[rc].astype(np.int64).to_numpy()
    if weight_col and weight_col.lower() in cols:
        wc = cols[weight_col.lower()]
        weights = df[wc].astype(np.float64).to_numpy()
    else:
        weights = np.ones(len(df), dtype=np.float64)

    M = int(papers.max()) + 1 if n_papers is None else int(n_papers)
    P = int(reviewers.max()) + 1 if n_reviewers is None else int(n_reviewers)
    if papers.min() < 0 or reviewers.min() < 0:
        raise ValueError("paper and reviewer indices must be nonnegative")
    if (papers >= M).any() or (reviewers >= P).any():
        raise ValueError(
            f"Index out of range: need n_papers>={papers.max()+1}, n_reviewers>={reviewers.max()+1}"
        )

    B = np.zeros((M, P), dtype=np.float64)
    for m, p, w in zip(papers, reviewers, weights):
        if w > 0:
            B[m, p] += float(w)
    return B, M, P


def load_aamas_conference_bids_csv(
    path: str | Path,
    *,
    count_yes: bool = True,
    count_maybe: bool = True,
) -> tuple[np.ndarray, int, int, dict]:
    """
    Load AAMAS / PrefLib-style bidding CSV with columns ``Bidder``, ``Submission``, ``Bid``.

    - Maps each distinct submission to a paper index ``0 .. M-1`` (sorted submission ids).
    - Maps each distinct bidder to a reviewer index ``0 .. P-1`` (sorted bidder ids).
    - ``yes`` and (optionally) ``maybe`` count as a positive bid (weight 1); ``conflict`` is skipped.
    """
    path = Path(path)
    df = pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "bidder" not in cols or "submission" not in cols or "bid" not in cols:
        raise ValueError(
            "Expected columns Bidder, Submission, Bid (see data/aamas_2021.csv)"
        )
    bc = cols["bidder"]
    sc = cols["submission"]
    bidc = cols["bid"]

    subs = pd.to_numeric(df[sc], errors="coerce")
    if subs.isna().any():
        raise ValueError("Submission column must be numeric (paper ids)")
    subs = subs.to_numpy(dtype=np.int64)
    bidders = df[bc].astype(str).to_numpy()
    bids = df[bidc].astype(str).str.strip().str.lower().to_numpy()

    sub_ids_sorted = sorted(np.unique(subs).tolist())
    bidder_ids_sorted = sorted(np.unique(bidders).tolist())
    sub_map = {int(s): i for i, s in enumerate(sub_ids_sorted)}
    bid_map = {str(b): i for i, b in enumerate(bidder_ids_sorted)}

    M, P = len(sub_map), len(bid_map)
    B = np.zeros((M, P), dtype=np.float64)

    for sub, bidr, bid in zip(subs, bidders, bids):
        if bid == "conflict":
            continue
        if bid == "yes" and count_yes:
            w = 1.0
        elif bid == "maybe" and count_maybe:
            w = 1.0
        else:
            continue
        m = sub_map[int(sub)]
        p = bid_map[str(bidr)]
        B[m, p] = 1.0 if B[m, p] == 0 else max(B[m, p], w)

    meta = {
        "submission_to_idx": sub_map,
        "bidder_to_idx": bid_map,
        "n_submissions": M,
        "n_bidders": P,
    }
    return B, M, P, meta


def load_aamas_bid_matrix(
    path: str | Path,
    *,
    n_papers: int | None = None,
    n_reviewers: int | None = None,
) -> tuple[np.ndarray, int, int]:
    """
    Load bid matrix from ``paper,reviewer`` edges or from ``Bidder,Submission,Bid`` conference CSV.
    """
    path = Path(path)
    peek = pd.read_csv(path, nrows=0)
    lowered = " ".join(str(c).strip().lower() for c in peek.columns)
    if "bidder" in lowered and "submission" in lowered:
        B, M, P, _meta = load_aamas_conference_bids_csv(path)
        if n_papers is not None and n_papers != M:
            raise ValueError(f"n_papers={n_papers} does not match inferred M={M}")
        if n_reviewers is not None and n_reviewers != P:
            raise ValueError(f"n_reviewers={n_reviewers} does not match inferred P={P}")
        return B, M, P
    return load_bid_edges_csv(
        path, n_papers=n_papers, n_reviewers=n_reviewers
    )


def load_paper_authorship_npy(path: str | Path, n_papers: int) -> np.ndarray:
    """Load ``(n_papers,)`` integer author indices aligned with paper order from the bid loader."""
    arr = np.load(path, allow_pickle=True)
    arr = np.asarray(arr)
    if arr.shape == ():
        raise ValueError("authorship array is scalar")
    arr = arr.ravel()
    if arr.size != n_papers:
        raise ValueError(
            f"aamas_authorship.npy length {arr.size} != n_papers={n_papers} "
            "(paper order = sorted unique submissions in the bids CSV)"
        )
    return arr.astype(np.int64, copy=False)


def thin_bid_matrix_to_density(
    B: np.ndarray,
    eta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Adjust which (paper, reviewer) pairs have a positive bid so that the fraction
    of nonzero cells among all M*P pairs is approximately ``eta``.

    Positive entries are treated as eligible bid slots; we subsample or add bids
    on zero cells (uniform among zeros) to reach the target count.
    """
    eta = float(np.clip(eta, 0.0, 1.0))
    M, P = B.shape
    total = M * P
    target_nz = int(round(eta * total))
    target_nz = max(0, min(total, target_nz))

    Bw = B.copy()
    pos = Bw > 0
    nz = int(pos.sum())
    flat = Bw.ravel()
    pos_i = np.flatnonzero(flat > 0)
    zero_i = np.flatnonzero(flat == 0)

    if target_nz <= nz and nz > 0:
        if target_nz == nz:
            return (Bw > 0).astype(float)
        keep = rng.choice(pos_i, size=target_nz, replace=False)
        new_flat = np.zeros_like(flat)
        new_flat[keep] = 1.0
        return new_flat.reshape(M, P)
    if target_nz > nz:
        need = target_nz - nz
        if need <= 0:
            return (Bw > 0).astype(float)
        if zero_i.size == 0:
            return (Bw > 0).astype(float)
        add = rng.choice(zero_i, size=min(need, zero_i.size), replace=False)
        out = (Bw > 0).astype(float)
        out.ravel()[add] = 1.0
        return out
    # target_nz == 0
    return np.zeros((M, P), dtype=float)


def sample_ring_paper_and_reviewer_indices(
    M: int,
    P: int,
    ring_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample ``ring_size`` distinct paper indices and ``ring_size`` distinct reviewer indices.

    Used so the planted ring is not aligned with reviewers ``0 .. k-1``, which would
    make the default top-by-row-sum detector trivially recover the ring.
    """
    if ring_size > min(M, P):
        raise ValueError(f"ring_size={ring_size} exceeds min(M,P)={min(M, P)}")
    ring_papers = rng.choice(M, size=ring_size, replace=False).astype(np.int64, copy=False)
    ring_reviewers = rng.choice(P, size=ring_size, replace=False).astype(np.int64, copy=False)
    return ring_papers, ring_reviewers


def build_sa_sp_sr_from_bids_and_ring(
    B: np.ndarray,
    ring_size: int,
    *,
    seed: int = 42,
    ring_author_share: float = 0.70,
    ring_reviewer_share: float = 0.20,
    ring_replicator_share: float = 0.10,
    background_author_share: float = 0.70,
    background_reviewer_share: float = 0.20,
    background_replicator_share: float = 0.10,
    paper_author_idx: np.ndarray | None = None,
    ring_papers: np.ndarray | None = None,
    ring_reviewers: np.ndarray | None = None,
    ring_collusion_strength: float = 1.0,
    ring_collusion_exponent: float = 5.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build SA, SP, SR compatible with ``assemble_gs``.

    If ``ring_papers`` and ``ring_reviewers`` are **None**, the ring is planted on
    manuscript and reviewer indices ``0 .. ring_size-1`` (legacy / trivial detection).

    If both are length-``ring_size`` arrays of **distinct** global indices, the same
    collusion pattern is embedded on those papers/reviewers (local slot ``i`` uses
    paper ``ring_papers[i]`` and reviewer ``ring_reviewers[i]``). Then the true
    colluder set is ``set(ring_reviewers)``, not ``{0,..,k-1}``.

    **Bid density coupling:** On ring manuscripts, reviewer shares ``SP[m]`` are a
    convex mix of (i) the same bid-following pattern used on non-ring rows from the
    (already thinned) matrix ``B``, and (ii) the planted clique pattern. The weight on
    the clique is ``ring_collusion_strength`` in ``[0, 1]`` (pass the same ``η`` used
    to thin ``B`` so low bid density weakens the collusion signal in the graph). At
    ``1.0``, ring rows ignore bids for ``SP`` (legacy behavior).

    The clique weight is ``ring_collusion_strength ** ring_collusion_exponent`` (default
    exponent ``5.5``), so moderate ``η`` still leaves substantial bid-driven mass on ring
    papers—closer to heatmaps where recovery ramps up mainly at high ``η`` and ``k``.
    Set ``ring_collusion_exponent=1`` for linear coupling ``w = η`` (strong collusion).
    """
    rng = default_rng(seed)
    M, P = B.shape
    if ring_size > min(M, P):
        raise ValueError(f"ring_size={ring_size} exceeds min(M,P)={min(M, P)}")
    if paper_author_idx is not None:
        pa = np.asarray(paper_author_idx, dtype=np.int64).ravel()
        if pa.size != M:
            raise ValueError("paper_author_idx must have length M")
        A = int(max(M, int(pa.max()) + 1 if pa.size else 0))
    else:
        pa = None
        A = M
    R = P

    if ring_papers is None and ring_reviewers is None:
        ring_papers = np.arange(ring_size, dtype=np.int64)
        ring_reviewers = np.arange(ring_size, dtype=np.int64)
    else:
        if ring_papers is None or ring_reviewers is None:
            raise ValueError("Provide both ring_papers and ring_reviewers, or neither")
        ring_papers = np.asarray(ring_papers, dtype=np.int64).ravel()
        ring_reviewers = np.asarray(ring_reviewers, dtype=np.int64).ravel()
        if ring_papers.shape != (ring_size,) or ring_reviewers.shape != (ring_size,):
            raise ValueError("ring_papers and ring_reviewers must have shape (ring_size,)")
        if len(np.unique(ring_papers)) != ring_size:
            raise ValueError("ring_papers must be distinct")
        if len(np.unique(ring_reviewers)) != ring_size:
            raise ValueError("ring_reviewers must be distinct")

    paper_to_local = {int(ring_papers[loc]): loc for loc in range(ring_size)}

    SA = np.zeros((M, A), dtype=float)
    SP = np.zeros((M, P), dtype=float)
    SR = np.zeros((M, R), dtype=float)

    reviewer_share_per_person = ring_reviewer_share / max(1, ring_size - 1)
    base = float(np.clip(ring_collusion_strength, 0.0, 1.0))
    exp = float(ring_collusion_exponent)
    if not np.isfinite(exp) or exp <= 0:
        raise ValueError("ring_collusion_exponent must be a finite positive float")
    w_ring = float(np.clip(base**exp, 0.0, 1.0))

    for m in range(M):
        if m in paper_to_local:
            loc = paper_to_local[m]
            if pa is not None:
                aidx = int(pa[m])
                if not (0 <= aidx < A):
                    raise ValueError(f"paper_author_idx[{m}]={aidx} out of range for A={A}")
                SA[m, aidx] = ring_author_share
            else:
                SA[m, m] = ring_author_share
            SP_ring = np.zeros(P, dtype=float)
            for loc_p in range(ring_size):
                if loc_p != loc:
                    SP_ring[int(ring_reviewers[loc_p])] = reviewer_share_per_person
            row = B[m].astype(float)
            s = row.sum()
            if s > 0:
                SP_bid = background_reviewer_share * (row / s)
            else:
                SP_bid = np.zeros(P, dtype=float)
                k_sel = min(P, max(1, int(rng.integers(1, min(6, P) + 1))))
                idx = rng.choice(P, size=k_sel, replace=False)
                SP_bid[idx] = background_reviewer_share / k_sel
            SP[m] = (1.0 - w_ring) * SP_bid + w_ring * SP_ring
            r_rep = int(rng.integers(0, R))
            SR[m, r_rep] = ring_replicator_share
        else:
            row = B[m].astype(float)
            s = row.sum()
            if pa is not None:
                aidx = int(pa[m])
                SA[m, aidx] = background_author_share
            else:
                SA[m, m] = background_author_share
            if s > 0:
                SP[m, :] = background_reviewer_share * (row / s)
            else:
                k = min(P, max(1, int(rng.integers(1, min(6, P) + 1))))
                idx = rng.choice(P, size=k, replace=False)
                SP[m, idx] = background_reviewer_share / k
            kR = min(R, max(1, int(rng.integers(1, min(4, R) + 1))))
            idxR = rng.choice(R, size=kR, replace=False)
            shares_R = rng.dirichlet(np.ones(kR))
            SR[m, idxR] = background_replicator_share * shares_R

    for m in range(M):
        row_sum = SA[m].sum() + SP[m].sum() + SR[m].sum()
        if row_sum > 0:
            SA[m] /= row_sum
            SP[m] /= row_sum
            SR[m] /= row_sum

    return SA, SP, SR
