#!/usr/bin/env python3
"""Check the three planted review structures in run_first_three.py.

Put this file next to run_first_three.py and run:
    python validate_first_three.py

It independently checks what was actually written into SP, using explicit
expected reviewer lists for each A/B/C/D paper. It also checks background
preservation, total reviewer shares, and the original Top-k evaluation call.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import run_first_three as experiment

# This table is independent of run_first_three.STRUCTURES.
# For each structure: author => intended reviewers of that person's paper.
EXPECTED = {
    "directed_cycle": {
        "A": ("D",), "B": ("A",), "C": ("B",), "D": ("C",)
    },
    "dense_reciprocal_group": {
        "A": ("B", "C", "D"), "B": ("A", "C", "D"),
        "C": ("A", "B", "D"), "D": ("A", "B", "C")
    },
    "overlapping_cycles": {
        "A": ("D",), "B": ("A", "C"), "C": ("B",), "D": ("C",)
    },
}
SHARE = 0.20
TOL = 1e-10
OUTPUT = experiment.ROOT / "results" / "first_three_validation"


def expected_edge_set(table):
    return {(reviewer, author) for author, reviewers in table.items()
            for reviewer in reviewers}


def verify_matrix(sp, baseline, papers, reviewers, expected):
    """Return row diagnostics and errors; check actual SP, not only labels."""
    messages = []
    records = []
    participant_names = "ABCD"
    other_mask = np.ones(sp.shape[0], dtype=bool)
    other_mask[np.asarray(papers, dtype=int)] = False
    if not np.allclose(sp[other_mask], baseline[other_mask], atol=TOL, rtol=0):
        messages.append("Unrelated paper rows changed.")

    for author_i, author in enumerate(participant_names):
        paper_id = int(papers[author_i])
        row = sp[paper_id]
        listed = expected[author]
        wanted = np.zeros(sp.shape[1], dtype=float)
        names_to_idx = {participant_names[k]: int(reviewers[k]) for k in range(4)}
        for name in listed:
            wanted[names_to_idx[name]] = SHARE / len(listed)
        actual = tuple(participant_names[k] for k in range(4)
                       if row[int(reviewers[k])] > TOL)
        passed = (np.allclose(row, wanted, atol=TOL, rtol=0)
                  and np.isclose(row.sum(), SHARE, atol=TOL)
                  and author not in actual)
        records.append({
            "paper_author": author,
            "expected_reviewers": ",".join(listed),
            "actual_reviewers": ",".join(actual),
            "expected_shares": "; ".join(f"{name}={SHARE/len(listed):.6f}" for name in listed),
            "actual_shares": "; ".join(f"{participant_names[k]}={row[int(reviewers[k])]:.6f}"
                                       for k in range(4) if row[int(reviewers[k])] > TOL),
            "paper_reviewer_share_total": round(float(row.sum()), 10),
            "unexpected_outside_reviewers": int(
                np.count_nonzero(row > TOL) - len(actual)),
            "passed": "PASS" if passed else "FAIL",
        })
        if not passed:
            messages.append(f"{author}'s paper has wrong reviewer shares.")
    return records, messages


def run_validation():
    if not np.isclose(experiment.STRENGTH, 1.0):
        raise RuntimeError("This manual check expects STRENGTH = 1.0 in run_first_three.py")
    if not np.isclose(experiment.REVIEWER_SHARE, SHARE):
        raise RuntimeError("Reviewer share should equal 0.20")
    if not experiment.DATA.exists():
        raise FileNotFoundError(f"AAMAS data missing: {experiment.DATA}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    base_bids, m, n = experiment.load_aamas_bid_matrix(experiment.DATA)
    conflicts = experiment.read_conflicts(experiment.DATA, m, n)
    sample_seed = 42
    all_records = []
    notes = ["Validation of run_first_three.py", "", "Source: actual SP matrix rows, seed 42", ""]
    pass_count = 0
    for density in (None, 0.60):
        label = "original_AAMAS" if density is None else "simulated_0.6"
        rng = np.random.default_rng(sample_seed)
        papers, reviewers = experiment.choose_four_participants(
            m, n, conflicts, sample_seed)
        bids = base_bids.copy() if density is None else experiment.thin_bid_matrix_to_density(
            base_bids, density, rng)
        bids[conflicts] = 0
        _, baseline, _ = experiment.build_sa_sp_sr_from_bids_and_ring(
            bids, 4, seed=sample_seed, ring_papers=papers,
            ring_reviewers=reviewers, ring_collusion_strength=0.0)
        baseline_snapshot = baseline.copy()
        notes.append(f"Background: {label}")
        notes.append("Chosen A,B,C,D paper matrix indices: " + ", ".join(map(str, papers)))
        notes.append("Chosen A,B,C,D reviewer indices: " + ", ".join(map(str, reviewers)))
        if np.any(conflicts[np.ix_(papers, reviewers)]):
            raise AssertionError("A sampled reviewer-paper pair is a declared conflict")
        for structure, expected in EXPECTED.items():
            actual_edges = {(experiment.NAMES[i], experiment.NAMES[j])
                            for i, j in experiment.STRUCTURES[structure]}
            if actual_edges != expected_edge_set(expected):
                raise AssertionError(f"STRUCTURES topology differs from expected: {structure}")
            sp = experiment.insert_structure(baseline, papers, reviewers,
                                             experiment.STRUCTURES[structure])
            rows, errors = verify_matrix(sp, baseline, papers, reviewers, expected)
            if not np.array_equal(baseline, baseline_snapshot):
                errors.append("Baseline was modified in-place.")
            if np.any(sp[conflicts] > TOL):
                # Only check the modified paper rows for conflict-free injection.
                if np.any(sp[np.ix_(papers, np.arange(n))][conflicts[papers]] > TOL):
                    errors.append("A modified paper includes a declared conflict.")
            selected = sp[papers][:, reviewers]
            within = selected.T @ selected
            actual_internal = float(np.triu(within, 1).sum())
            expected_internal = {
                "directed_cycle": 0.0,
                "dense_reciprocal_group": 6 * 2 * (SHARE/3)**2,
                "overlapping_cycles": (SHARE/2)**2,
            }[structure]
            if not np.isclose(actual_internal, expected_internal, atol=TOL):
                errors.append("Incorrect co-review weight on the four planted papers")
            # Verify the same detector is used on every structure.
            w = sp.T @ sp
            detected = experiment.compute_detection_metrics(
                w, 4, set(map(int, reviewers)))
            if len(detected["detected_colluders"].split(",")) != 4:
                errors.append("The detector did not return exactly four reviewers")
            for row in rows:
                all_records.append({"background": label,
                                    "structure": structure, **row})
            if errors:
                notes.append(f"  FAIL {structure}: {'; '.join(errors)}")
            else:
                pass_count += 1
                notes.append(f"  PASS {structure}: {len(rows)} papers; "
                             f"planted-paper internal weight {actual_internal:.6f}; "
                             f"detector found {detected['overlap_count']}/4")
        notes.append("")

    # Prove the verifier catches an intentionally corrupted planted review.
    p, r = experiment.choose_four_participants(m, n, conflicts, sample_seed)
    sp0 = experiment.insert_structure(baseline, p, r,
                                      experiment.STRUCTURES["directed_cycle"])
    broken_sp = sp0.copy()
    broken_sp[int(p[1]), int(r[0])] = 0.0  # Remove expected A -> B.
    _, negative_errors = verify_matrix(
        broken_sp, baseline, p, r, EXPECTED["directed_cycle"])
    if not negative_errors:
        raise AssertionError("Validation failed to catch an intentionally missing A -> B")
    notes.append("PASS negative test: removing A -> B triggers an expected validation error")
    notes.append("")
    notes.append("Important design caveat: A/B/C/D are synthetic links between four")
    notes.append("selected reviewer IDs and four selected paper IDs. The experiment")
    notes.append("does not establish that reviewer A is the real-world author of")
    notes.append("paper A. For actual reviewer-author cycles, join verified identities")
    notes.append("and model mutual consent before interpreting the results as such.")
    notes.append("")
    notes.append(f"Checks passed: {pass_count}/6 scenarios (2 backgrounds x 3 structures)")
    pd.DataFrame(all_records).to_csv(OUTPUT / "manual_relationship_check.csv", index=False)
    (OUTPUT / "validation_report.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("\n".join(notes))
    print(f"\nOpen this folder: {OUTPUT}")
    if pass_count != 6:
        raise RuntimeError("Some checks failed. Inspect validation_report.txt")


if __name__ == "__main__":
    run_validation()
