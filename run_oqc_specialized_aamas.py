#!/usr/bin/env python3
"""
Call the upstream **OQC-Specialized** detector on AAMAS without copying their code.

Install the package from GitHub, keep a normal **git clone** of the same repo for
``scripts/detection_eval.py`` (that script is not shipped as a pip entry point).

1. ``pip install -r requirements.txt``  (or ``pip install -e <clone>``)
2. ``git clone https://github.com/chuyinghuo/peer-review-collusion-detection.git`` somewhere
3. ``export PEER_REVIEW_COLLUSION_ROOT=/path/to/clone``  **or** pass ``--repo /path/to/clone``
4. Ensure ``data/aamas_2021.csv``, ``data/aamas_authorship.npy``, ``data/aamas_text.npy`` exist here.

Then::

    python3 run_oqc_specialized_aamas.py

**OQC-Specialized** maps to ``-m oqc_local_adaptive`` (adaptive α for planted size k).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_NEEDED = (
    "aamas_2021.csv",
    "aamas_authorship.npy",
    "aamas_text.npy",
)
ENV_ROOT = "PEER_REVIEW_COLLUSION_ROOT"

_UPSTREAM_PATH_HINT = (
    f"Set {ENV_ROOT} to the real directory where you cloned the repo "
    '(not the README placeholder "/path/to/peer-review-collusion-detection"). '
    "Example: export PEER_REVIEW_COLLUSION_ROOT=\"$HOME/peer-review-collusion-detection\""
)


def validate_peer_review_clone_root(root: Path) -> Path:
    """Resolve *root*, refuse obvious README placeholders, require clone layout."""
    p = root.expanduser()
    try:
        p = p.resolve()
    except OSError as e:
        print(f"Invalid upstream path {root}: {e}\n{_UPSTREAM_PATH_HINT}", file=sys.stderr)
        raise SystemExit(1) from e
    ap = p.as_posix()
    if ap.startswith("/path/"):
        print(
            f"Refusing upstream path {p}: it looks like a /path/to/... placeholder.\n"
            f"{_UPSTREAM_PATH_HINT}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if not p.is_dir():
        print(
            f"Upstream path is not a directory: {p}\n{_UPSTREAM_PATH_HINT}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    det = p / "scripts" / "detection_eval.py"
    if not det.is_file():
        print(
            f"Missing {det}. --repo / {ENV_ROOT} must be the repository root.\n"
            f"{_UPSTREAM_PATH_HINT}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return p


def _sync_data_file(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)


def ensure_aamas_datasets(our_data: Path, ext_datasets: Path) -> None:
    ext_datasets.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in DATA_NEEDED:
        src = our_data / name
        if not src.is_file():
            missing.append(str(src))
            continue
        _sync_data_file(src, ext_datasets / name)
    if missing:
        raise FileNotFoundError(
            "Missing required files under data/:\n  "
            + "\n  ".join(missing)
            + "\nSee https://github.com/chuyinghuo/peer-review-collusion-detection readme for dataset prep."
        )


def resolve_upstream_root(repo: Path | None) -> Path:
    if repo is not None:
        return validate_peer_review_clone_root(repo)
    env = os.environ.get(ENV_ROOT, "").strip()
    if env:
        return validate_peer_review_clone_root(Path(env))
    print(
        f"Set {ENV_ROOT} to your clone of peer-review-collusion-detection, "
        "or pass --repo with the real clone directory.\n\n"
        "  git clone https://github.com/chuyinghuo/peer-review-collusion-detection.git \"$HOME/peer-review-collusion-detection\"\n"
        f"  export {ENV_ROOT}=\"$HOME/peer-review-collusion-detection\"\n",
        file=sys.stderr,
    )
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run OQC-Specialized (oqc_local_adaptive) on AAMAS via upstream detection_eval.py.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Root of your clone of peer-review-collusion-detection (else env PEER_REVIEW_COLLUSION_ROOT)",
    )
    parser.add_argument(
        "--method",
        "-m",
        default="oqc_local_adaptive",
        help="Passed to detection_eval.py -m (default: oqc_local_adaptive).",
    )
    parser.add_argument("--k-min", "-kn", type=int, default=2)
    parser.add_argument("--k-max", "-kx", type=int, default=35)
    parser.add_argument("--gamma-min", "-gn", type=float, default=0.5)
    parser.add_argument("--gamma-max", "-gx", type=float, default=1.0)
    parser.add_argument("--gamma-step", "-gs", type=float, default=0.1)
    parser.add_argument("--num-trials", "-t", type=int, default=10)
    parser.add_argument("--bipartite", "-bp", action="store_true")
    parser.add_argument("--graph-type", "-g", default=None)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Directory with aamas_2021.csv, aamas_authorship.npy, aamas_text.npy",
    )
    args = parser.parse_args()

    upstream = resolve_upstream_root(args.repo)
    script = upstream / "scripts" / "detection_eval.py"
    if not script.is_file():
        print(f"Not found: {script}\nIs --repo / ${ENV_ROOT} the repository root?", file=sys.stderr)
        sys.exit(1)

    ensure_aamas_datasets(args.data_dir, upstream / "datasets")

    cmd = [
        sys.executable,
        str(script),
        "aamas_sub3",
        "-m",
        args.method,
        "-kn",
        str(args.k_min),
        "-kx",
        str(args.k_max),
        "-gn",
        str(args.gamma_min),
        "-gx",
        str(args.gamma_max),
        "-gs",
        str(args.gamma_step),
        "-t",
        str(args.num_trials),
    ]
    if args.bipartite:
        cmd.append("-bp")
    if args.graph_type is not None:
        cmd.extend(["-g", args.graph_type])

    print("Running:", " ".join(cmd), file=sys.stderr)
    print("cwd:", upstream, file=sys.stderr)
    raise_ = subprocess.run(cmd, cwd=str(upstream), env=os.environ.copy())
    raise SystemExit(raise_.returncode)


if __name__ == "__main__":
    main()
