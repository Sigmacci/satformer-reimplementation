"""Generate SR(3-10), SR(20), SR(40), and SR(60) benchmarks using project utils."""

import argparse
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# Ensure project root is on sys.path when invoked as a script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.random_dataset import RandomDataset


BENCHMARK_SPECS = [
    ("SR(3-10)", 3, 10),
    ("SR(20)", 20, 20),
    ("SR(40)", 40, 40),
    ("SR(60)", 60, 60),
]


def build_args(min_n: int, max_n: int, n_pairs: int, community: bool, disable_core: bool):
    return SimpleNamespace(
        dataset="random",
        min_n=min_n,
        max_n=max_n,
        n_pairs=n_pairs,
        random_augment=1,
        cv_ratio=-1,
        community=community,
        disable_core=disable_core,
        p_k_2=0.3,
        p_geo=0.4,
        gate2index={"VAR": 0, "NEGVAR": 1, "CLAUSE": 2, "PO": 3},
        tmp_dir=str(ROOT_DIR / "tmp"),
    )


def main():
    parser = argparse.ArgumentParser(description="Generate SR benchmark datasets.")
    parser.add_argument("--root", type=str, default=str(ROOT_DIR / "data"), help="Output root directory")
    parser.add_argument("--n-pairs", type=int, default=100, help="Number of SAT/UNSAT pairs per benchmark")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--community", action="store_true", help="Reorder clauses by Louvain community")
    parser.add_argument("--use-core", action="store_true", help="Compute UNSAT core via picomus (requires picomus binary)")
    cli_args = parser.parse_args()

    random.seed(cli_args.seed)
    np.random.seed(cli_args.seed)
    torch.manual_seed(cli_args.seed)

    os.makedirs(cli_args.root, exist_ok=True)
    if cli_args.use_core:
        os.makedirs(ROOT_DIR / "tmp", exist_ok=True)

    for label, min_n, max_n in BENCHMARK_SPECS:
        print(f"\n=== Generating {label} ({cli_args.n_pairs} pairs = {2 * cli_args.n_pairs} instances) ===")
        args = build_args(
            min_n=min_n,
            max_n=max_n,
            n_pairs=cli_args.n_pairs,
            community=cli_args.community,
            disable_core=not cli_args.use_core,
        )
        ds = RandomDataset(root=cli_args.root, args=args)
        sample = ds[0]
        print(
            f"Saved {label} -> {ds.processed_paths[0]} | "
            f"len={len(ds)}, sample(n_vars={sample.n_vars}, n_clauses={sample.n_clauses}, y={sample.y.item()})"
        )


if __name__ == "__main__":
    main()
