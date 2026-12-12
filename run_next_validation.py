#!/usr/bin/env python3
"""Two follow-up checks for the first three Liberata collusion scenarios.

Put this next to run_first_three.py and run: python run_next_validation.py
The paper/reviewer A-D identities are intentionally SYNTHETIC. AAMAS authorship
and bidding data do not contain a verified common real-person identifier.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import run_first_three as exp

OUT = exp.ROOT / 'results' / 'next_validation'
K = 4
PAPER_REVIEW_SHARE = 0.20
NAME = 'ABCD'
# Independent of exp.STRUCTURES, so a typo there can be caught.
EXPECTED = {
    'directed_cycle': {'A': ('D',), 'B': ('A',), 'C': ('B',), 'D': ('C',)},
    'dense_reciprocal_group': {'A': ('B', 'C', 'D'), 'B': ('A', 'C', 'D'),
                               'C': ('A', 'B', 'D'), 'D': ('A', 'B', 'C')},
    'overlapping_cycles': {'A': ('D',), 'B': ('A', 'C'),
                           'C': ('B',), 'D': ('C',)},
}
SEEDS = range(42, 72)  # 30 random placements per setting
BACKGROUNDS = (None, 0.60)
STRENGTHS = (0.5, 1.0)
SHARE_RULES = ('per_paper', 'per_link')
TOL = 1e-10


def assert_topologies():
    for structure, author_to_reviewers in EXPECTED.items():
        expected = {(NAME.index(r), NAME.index(a))
                    for a, reviewers in author_to_reviewers.items() for r in reviewers}
        actual = set(map(tuple, exp.STRUCTURES[structure]))
        assert expected == actual, f'{structure}: Notion topology and code disagree'
        assert len(actual) == len(exp.STRUCTURES[structure])
        assert all(r != a for r, a in actual), 'Self review in planted links'


def clean_background_on_selected_papers(base_sp, papers, reviewers, conflicts):
    """Exclude synthetic self-review and real declared conflicts on four papers.

    This cleaned background is shared by all treatments, so the comparison is paired.
    """
    clean = base_sp.copy()
    for i, paper in enumerate(papers):
        row = clean[int(paper)]
        row[conflicts[int(paper)]] = 0
        row[int(reviewers[i])] = 0  # synthetic person i cannot review own paper
        total = row.sum()
        if total <= TOL:
            # Rare fallback: eligible outside reviewer, deterministically chosen.
            eligible = np.flatnonzero(~conflicts[int(paper)])
            eligible = eligible[eligible != int(reviewers[i])]
            if not eligible.size:
                raise RuntimeError('No eligible non-self reviewer for a selected paper')
            row[int(eligible[0])] = PAPER_REVIEW_SHARE
        else:
            row *= PAPER_REVIEW_SHARE / total
    return clean


def insert_pattern(base_sp, papers, reviewers, author_map, strength, rule):
    """Return SP with planted links, preserving 0.20 total reviewer share per paper.

    per_paper: planted reviewers share 0.20 equally, then mix with background.
    per_link: each planted link gets strength * 0.20/3; leftover mass is background.
    """
    if rule not in SHARE_RULES or not (0 <= strength <= 1):
        raise ValueError('Bad sensitivity setting')
    new_sp = base_sp.copy()
    for ai, author in enumerate(NAME):
        reviewer_names = author_map[author]
        paper = int(papers[ai])
        row0 = base_sp[paper]
        planted = np.zeros_like(row0)
        ids = [int(reviewers[NAME.index(r)]) for r in reviewer_names]
        if rule == 'per_paper':
            planted[ids] = PAPER_REVIEW_SHARE / len(ids)
            new_sp[paper] = (1 - strength) * row0 + strength * planted
        else:
            per_link = PAPER_REVIEW_SHARE / 3
            planted[ids] = strength * per_link
            remaining = PAPER_REVIEW_SHARE - planted.sum()
            if remaining < -TOL:
                raise AssertionError('Planted mass exceeds reviewer budget')
            new_sp[paper] = planted + (remaining / PAPER_REVIEW_SHARE) * row0
    return new_sp


def score_rows(sp):
    """Same off-diagonal row sums as SP.T @ SP, calculated without dense W."""
    return (sp * (sp.sum(axis=1, keepdims=True) - sp)).sum(axis=0)


def selected_metrics(scores, truth):
    selected = set(int(i) for i in np.argsort(scores)[-K:])
    n_found = len(selected & truth)
    return n_found, n_found / (2 * K - n_found), ','.join(map(str, sorted(selected)))


def group_internal_weight(sp, papers, reviewers):
    # Only the four planted papers: clearer signal of the injected topology.
    p = sp[np.asarray(papers, int)][:, np.asarray(reviewers, int)]
    w = p.T @ p
    return float(np.triu(w, 1).sum())


def check_exact_matrix(sp, clean_base, papers, reviewers, structure, conflicts):
    """Check full planted paper rows, share budget and non-selected rows."""
    errs, records = [], []
    mask = np.ones(sp.shape[0], dtype=bool)
    mask[np.asarray(papers, int)] = False
    if not np.allclose(sp[mask], clean_base[mask], atol=TOL, rtol=0):
        errs.append('Unselected paper rows were changed')
    for ai, author in enumerate(NAME):
        paper = int(papers[ai])
        expected_revs = EXPECTED[structure][author]
        want = np.zeros(sp.shape[1], dtype=float)
        for reviewer in expected_revs:
            want[int(reviewers[NAME.index(reviewer)])] = PAPER_REVIEW_SHARE / len(expected_revs)
        actual_revs = tuple(NAME[i] for i in range(K) if sp[paper, reviewers[i]] > TOL)
        passed = (np.allclose(sp[paper], want, atol=TOL, rtol=0)
                  and np.isclose(sp[paper].sum(), PAPER_REVIEW_SHARE, atol=TOL)
                  and actual_revs == tuple(r for r in NAME if r in expected_revs)
                  and not np.any(sp[paper, conflicts[paper]] > TOL)
                  and sp[paper, reviewers[ai]] <= TOL)
        if not passed:
            errs.append(f'{structure}: author {author}, paper row {paper} failed')
        records.append({
            'structure': structure, 'author_label': author,
            'paper_matrix_row': paper,
            'expected_reviewers': ','.join(expected_revs),
            'observed_reviewers': ','.join(actual_revs),
            'reviewer_share_sum': round(float(sp[paper].sum()), 10),
            'pass': 'PASS' if passed else 'FAIL',
        })
    return records, errs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert_topologies()
    if not exp.DATA.exists():
        raise FileNotFoundError(f'Missing data: {exp.DATA}')

    bids0, m, n = exp.load_aamas_bid_matrix(exp.DATA)
    conflicts = exp.read_conflicts(exp.DATA, m, n)
    authorship = exp.ROOT / 'data' / 'aamas_authorship.npy'
    author_shape = None
    if authorship.exists():
        a = np.load(authorship, allow_pickle=False)
        author_shape = a.shape
        if a.ndim != 2 or a.shape[0] != m:
            raise AssertionError(f'Unexpected AAMAS author matrix shape {a.shape}')

    raw, manual, identities = [], [], []
    negative_checked = False
    parity_checked = False
    for density in BACKGROUNDS:
        background_name = 'original_AAMAS' if density is None else f'simulated_{density:g}'
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            papers, reviewers = exp.choose_four_participants(m, n, conflicts, seed)
            if len(set(papers)) != K or len(set(reviewers)) != K:
                raise AssertionError('Repeated paper/reviewer in the selected synthetic group')
            if np.any(conflicts[np.ix_(papers, reviewers)]):
                raise AssertionError('Conflict among sampled synthetic group pairs')
            bids = (bids0.copy() if density is None else
                    exp.thin_bid_matrix_to_density(bids0, density, rng))
            bids[conflicts] = 0
            sa, sp0, _ = exp.build_sa_sp_sr_from_bids_and_ring(
                bids, K, seed=seed, ring_papers=papers,
                ring_reviewers=reviewers, ring_collusion_strength=0.0,
            )
            for j, name in enumerate(NAME):
                # With paper_author_idx=None, a synthetic author occupies
                # author column equal to the selected paper row.
                paper = int(papers[j])
                author_index = paper
                author_ok = (np.isclose(sa[paper, author_index], 0.70)
                             and np.count_nonzero(sa[paper] > TOL) == 1)
                if not author_ok:
                    raise AssertionError(f'Synthetic author identity mismatch for {name}')
                identities.append({
                    'background': background_name, 'seed': seed, 'person': name,
                    'paper_index': paper, 'synthetic_author_column': author_index,
                    'author_share': float(sa[paper, author_index]),
                    'reviewer_index': int(reviewers[j]),
                    'synthetic_identity_check': 'PASS',
                    'verified_real_person': False,
                    'reason': 'Author/reviewer shared real-person ID unavailable',
                })
            base = clean_background_on_selected_papers(sp0, papers, reviewers, conflicts)
            before = base.copy()
            score0 = score_rows(base)
            truth = set(map(int, reviewers))
            found0, j0, _ = selected_metrics(score0, truth)

            for structure, author_map in EXPECTED.items():
                for rule in SHARE_RULES:
                    for strength in STRENGTHS:
                        sp = insert_pattern(base, papers, reviewers, author_map, strength, rule)
                        if not np.array_equal(base, before):
                            raise AssertionError('Baseline was changed by insertion')
                        if not np.allclose(sp.sum(axis=1)[papers], PAPER_REVIEW_SHARE,
                                           atol=1e-9, rtol=0):
                            raise AssertionError('A planted paper does not total 0.20')
                        if any(sp[int(papers[i]), int(reviewers[i])] > TOL for i in range(K)):
                            raise AssertionError('Synthetic self-review observed')
                        if np.any(sp[np.asarray(papers)][:, :][conflicts[papers]] > TOL):
                            raise AssertionError('Reviewer conflict on planted paper')
                        scores = score_rows(sp)
                        recovered, jacc, pred = selected_metrics(scores, truth)
                        raw.append({
                            'background': background_name, 'seed': seed,
                            'structure': structure, 'share_rule': rule,
                            'strength': strength, 'n_people': K,
                            'n_links': sum(map(len, author_map.values())),
                            'baseline_members_found': found0, 'baseline_jaccard': j0,
                            'members_found': recovered, 'jaccard': jacc,
                            'delta_jaccard': jacc - j0,
                            'internal_weight_4_papers': group_internal_weight(sp, papers, reviewers),
                            'detected_reviewer_indices': pred,
                        })

                        if strength == 1.0 and rule == 'per_paper':
                            rows, errors = check_exact_matrix(sp, base, papers, reviewers,
                                                              structure, conflicts)
                            for r in rows:
                                manual.append({'background': background_name, 'seed': seed, **r})
                            if errors:
                                raise AssertionError('; '.join(errors))
                            if not negative_checked:
                                wrong = sp.copy()
                                wrong[int(papers[1]), int(reviewers[0])] = 0
                                _rows, wrong_errors = check_exact_matrix(
                                    wrong, base, papers, reviewers, structure, conflicts)
                                if structure == 'directed_cycle' and not wrong_errors:
                                    raise AssertionError('Negative test did not catch A -> B deletion')
                                if structure == 'directed_cycle':
                                    negative_checked = True

                        if not parity_checked:
                            # Verify fast score calculation exactly matches original detector.
                            exact_w = sp.T @ sp
                            exact = exp.compute_detection_metrics(exact_w, K, truth)
                            if not np.allclose(scores,
                                               exact_w.sum(axis=1) - np.diag(exact_w),
                                               atol=1e-10, rtol=1e-9):
                                raise AssertionError('Score calculation differs from original')
                            if not np.isclose(jacc, exact['jaccard']):
                                raise AssertionError('Top-k Jaccard differs from original')
                            parity_checked = True

    df = pd.DataFrame(raw)
    group_cols = ['background', 'structure', 'share_rule', 'strength', 'n_people', 'n_links']
    summary = (df.groupby(group_cols, as_index=False, sort=False)
               .agg(trials=('seed', 'size'),
                    mean_members_found=('members_found', 'mean'),
                    sd_members_found=('members_found', 'std'),
                    mean_jaccard=('jaccard', 'mean'),
                    sd_jaccard=('jaccard', 'std'),
                    min_jaccard=('jaccard', 'min'),
                    max_jaccard=('jaccard', 'max'),
                    all_four_rate=('members_found', lambda x: float((x == 4).mean())),
                    mean_baseline_jaccard=('baseline_jaccard', 'mean'),
                    mean_delta_jaccard=('delta_jaccard', 'mean'),
                    mean_internal_weight=('internal_weight_4_papers', 'mean')))
    df.to_csv(OUT / 'sensitivity_individual_runs.csv', index=False)
    summary.to_csv(OUT / 'sensitivity_summary.csv', index=False)
    pd.DataFrame(manual).to_csv(OUT / 'manual_relationship_checks_all_seeds.csv', index=False)
    pd.DataFrame(identities).to_csv(OUT / 'synthetic_identity_map.csv', index=False)

    n_manual = len(manual)
    n_pass = sum(r['pass'] == 'PASS' for r in manual)
    if n_manual != n_pass or not negative_checked or not parity_checked:
        raise AssertionError('One or more checks did not pass')
    lines = [
        'Liberata first-three follow-up validation',
        '',
        f'AAMAS background: {m} papers, {n} reviewers.',
        f'Original authorship array shape: {author_shape}.',
        'Real author to reviewer identity: UNVERIFIED (no shared person-id crosswalk).',
        'A/B/C/D: synthetic identity mapping, including SA author columns, checked.',
        f'Exact planted review rows: {n_pass}/{n_manual} PASS.',
        'Negative test (remove A -> B): PASS.',
        'Fast detector vs original Top-k detector: PASS.',
        '',
        'Sensitivity design: 30 placements x 2 backgrounds x 3 structures x 2 strengths',
        'x 2 share rules. Same paper/reviewer placement across structures for each seed.',
        'per_paper: plant total 0.20 per target paper, split among selected reviewers.',
        'per_link: each planted link receives strength x 0.20/3, background receives remainder.',
        '',
        'Interpretation: Differences are influenced by topology, number of links and',
        'share allocation. AAMAS author data do not establish common real identities.',
        'Mutual consent and actual review assignment are not modeled.',
        '',
        'Output: sensitivity_summary.csv, sensitivity_individual_runs.csv,',
        'manual_relationship_checks_all_seeds.csv, synthetic_identity_map.csv',
    ]
    (OUT / 'validation_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('\nSelected sensitivity rows (per_paper, strength=1.0):')
    show = summary[(summary['share_rule'] == 'per_paper')
                   & (summary['strength'] == 1.0)]
    print(show[['background', 'structure', 'trials', 'mean_members_found',
                'mean_jaccard', 'mean_internal_weight']].round(3).to_string(index=False))
    print(f'\nFinished! Open: {OUT}')


if __name__ == '__main__':
    main()
