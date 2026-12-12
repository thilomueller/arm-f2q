"""Redraw the published depth-calibration heatmaps from their rounded annotations."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [4, 16, 64, 256, 1024, 4096, 16384]
PROBLEMS = {
    'hubbard': ['4x4', '5x5', '6x6', '7x7', '8x8', '9x9'],
    'molecular': ['h2', 'lih', 'h2o', 'ch4', 'o2', 'naf'],
}
LABELS = {'h2': 'H₂', 'lih': 'LiH', 'h2o': 'H₂O', 'ch4': 'CH₄', 'o2': 'O₂', 'naf': 'NaF'}


def load_grid(family):
    path = ROOT / f'data/results/calibration/{family}_depth.csv'
    with path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    values = {(r['problem'], int(r['rounds']), int(r['samples_per_step'])):
              float(r['median_improvement_percent']) for r in rows}
    assert len(rows) == len(values) == 420
    return {problem: np.array([[values[problem, d, s] for s in SAMPLES]
                               for d in range(1, 11)]) for problem in PROBLEMS[family]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reproduction/output')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for family in PROBLEMS:
        grids = load_grid(family)
        bound = 20 if family == 'hubbard' else 25
        # All panels share the same color scale within each benchmark family.
        bound = max(bound, max(abs(grid).max() for grid in grids.values()))
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
        for ax, (problem, grid) in zip(axes.flat, grids.items()):
            image = ax.imshow(grid, origin='lower', aspect='auto', cmap='RdBu_r',
                              vmin=-bound, vmax=bound)
            title = LABELS.get(problem, problem.replace('x', ' × ') + ' Hubbard')
            ax.set_title(title + (' (STO-3G)' if family == 'molecular' else ''))
            ax.set_xticks(range(len(SAMPLES)), SAMPLES, rotation=35, ha='right')
            ax.set_yticks(range(10), range(1, 11))
            ax.set_xlabel('Samples per optimizer step')
            ax.set_ylabel('Ansatz rounds')
            for i, j in np.ndindex(grid.shape):
                value = grid[i, j]
                ax.text(j, i, f'{value:+.1f}', ha='center', va='center', fontsize=7,
                        color='white' if abs(value) > 0.6 * bound else 'black')
        fig.colorbar(image, ax=axes, label='Improvement over reference (%)', shrink=.85)
        fig.savefig(args.output / f'{family}_depth_calibration.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
