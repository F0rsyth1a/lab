import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, 'outputs', 'logs')
FIG_DIR = os.path.join(BASE_DIR, 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = {
    'baseline':      '#333333',
    'MLP z=8':       '#1f77b4',
    'MLP z=32':      '#ff7f0e',
    'MLP z=128':     '#2ca02c',
    'Linear z=8':    '#d62728',
    'Linear z=32':   '#9467bd',
    'Linear z=128':  '#8c564b',
}


def load_csv(filename):
    records = []
    path = os.path.join(LOG_DIR, filename)
    if not os.path.exists(path):
        return records
    import csv
    with open(path) as f:
        for row in csv.DictReader(f):
            records.append({
                'epoch': int(row['epoch']),
                'train_loss': float(row['train_loss']),
                'train_acc': float(row['train_acc']),
                'test_acc': float(row['test_acc']),
            })
    return records


def load_z_norms():
    """Parse console.txt to extract |z| per epoch for each mapping variant."""
    path = os.path.join(BASE_DIR, 'outputs', 'console.txt')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        text = f.read()

    blocks = re.split(r'---\s+(.+?)\s+---', text)[1:]
    z_data = {}
    for i in range(0, len(blocks), 2):
        header = blocks[i].strip()
        body = blocks[i + 1]
        records = []
        for m in re.finditer(r'Epoch\s+(\d+):.*?\|z\|=([\d.]+)', body):
            records.append((int(m.group(1)), float(m.group(2))))
        if records:
            z_data[header] = records
    return z_data


def main():
    baseline = load_csv('baseline.csv')
    if not baseline:
        baseline = load_csv('metrics_20260701_040344.csv')

    csv_map = {
        'MLP z=8':    'mapping_mlp_z8.csv',
        'MLP z=32':   'mapping_mlp_z32.csv',
        'MLP z=128':  'mapping_mlp_z128.csv',
        'Linear z=8':  'mapping_linear_z8.csv',
        'Linear z=32': 'mapping_linear_z32.csv',
        'Linear z=128':'mapping_linear_z128.csv',
    }

    records_map = {}
    for label, fname in csv_map.items():
        recs = load_csv(fname)
        if recs:
            records_map[label] = recs

    z_norms = load_z_norms()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Test Accuracy ---
    ax = axes[0]
    if baseline:
        ax.plot([r['epoch'] for r in baseline], [r['test_acc'] for r in baseline],
                color=COLORS['baseline'], linewidth=2, label='Baseline (trained)')
    for label, recs in records_map.items():
        ax.plot([r['epoch'] for r in recs], [r['test_acc'] for r in recs],
                color=COLORS.get(label, 'gray'), linewidth=1.2, label=label)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Test Accuracy Convergence')
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(True, alpha=0.3)

    # --- Training Loss ---
    ax = axes[1]
    if baseline:
        ax.semilogy([r['epoch'] for r in baseline], [r['train_loss'] for r in baseline],
                     color=COLORS['baseline'], linewidth=2, label='Baseline (trained)')
    for label, recs in records_map.items():
        ax.semilogy([r['epoch'] for r in recs], [r['train_loss'] for r in recs],
                     color=COLORS.get(label, 'gray'), linewidth=1.2, label=label)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss (log scale)')
    ax.set_title('Training Loss Convergence')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Figure 4: Convergence — All Variants', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(FIG_DIR, 'convergence.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

    # --- Latent norm |z| over time ---
    if z_norms:
        n = len(z_norms)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig2, axes2 = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
        if rows * cols == 1:
            axes2 = [axes2]
        else:
            axes2 = axes2.flatten()
        for idx, (name, pairs) in enumerate(z_norms.items()):
            ax = axes2[idx]
            epochs = [p[0] for p in pairs]
            norms = [p[1] for p in pairs]
            ax.plot(epochs, norms, 'o-', markersize=3, color=COLORS.get(name, 'gray'))
            ax.set_title(name, fontsize=9)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('|z|')
            ax.grid(True, alpha=0.3)
        for ax in axes2[len(z_norms):]:
            ax.axis('off')
        plt.suptitle('Latent Vector Norm |z| over Training', fontsize=12, fontweight='bold')
        plt.tight_layout()
        path2 = os.path.join(FIG_DIR, 'latent_norm.png')
        plt.savefig(path2, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {path2}')


if __name__ == '__main__':
    main()
