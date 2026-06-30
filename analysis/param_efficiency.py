import os
import sys
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    path = os.path.join(BASE_DIR, 'outputs', 'logs', 'ablation_results.csv')
    with open(path) as f:
        results = list(csv.DictReader(f))

    mlp = [r for r in results if r['mode'] == 'MLP']
    lin = [r for r in results if r['mode'] == 'Linear']

    BASELINE_PARAMS = None
    sys.path.insert(0, BASE_DIR)
    from models.cnn import CNN
    BASELINE_PARAMS = CNN().count_params()
    BASELINE_ACC = 99.09

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    ax.scatter([BASELINE_PARAMS], [BASELINE_ACC], marker='*', s=250, color='#333333',
               edgecolors='black', linewidths=0.5, zorder=10, label='Baseline CNN')

    mlp_params = [int(r['params']) for r in mlp]
    mlp_accs = [float(r['test_acc']) for r in mlp]
    ax.scatter(mlp_params, mlp_accs, marker='o', s=100, color='#1f77b4', edgecolors='white', zorder=8, label='Mapping MLP')
    for p, a, r in zip(mlp_params, mlp_accs, mlp):
        ax.annotate(f"z={r['latent_dim']}", (p, a), textcoords='offset points',
                     xytext=(0, -14), ha='center', fontsize=8, color='#1f77b4')

    lin_params = [int(r['params']) for r in lin]
    lin_accs = [float(r['test_acc']) for r in lin]
    ax.scatter(lin_params, lin_accs, marker='^', s=100, color='#d62728', edgecolors='white', zorder=8, label='Mapping Linear')
    for p, a, r in zip(lin_params, lin_accs, lin):
        ax.annotate(f"z={r['latent_dim']}", (p, a), textcoords='offset points',
                     xytext=(0, 10), ha='center', fontsize=8, color='#d62728')

    best_idx = np.argmin(lin_params)
    ax.annotate(f' BEST: {lin_params[best_idx]:,} params\n        {lin_accs[best_idx]:.2f}% accuracy',
                (lin_params[best_idx], lin_accs[best_idx]),
                textcoords='offset points', xytext=(40, 20),
                fontsize=9, color='#d62728', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2))

    ax.set_xlabel('Trainable Parameters')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Figure 6: Parameter Efficiency\n(Trainable params vs Test Accuracy)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)

    ax.set_xlim(-5000, max(mlp_params + lin_params + [BASELINE_PARAMS]) * 1.08)
    ax.set_ylim(98.7, 99.25)

    plt.tight_layout()
    filepath = os.path.join(FIG_DIR, 'param_efficiency.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {filepath}')

    print(f'\n{"Model":<20} {"Params":>10} {"Test Acc":>10} {"Params/Baseline":>15}')
    print('-' * 60)
    print(f'{"Baseline CNN":<20} {BASELINE_PARAMS:>10,} {BASELINE_ACC:>9.2f}% {"1.0x":>15}')
    for r in sorted(results, key=lambda x: int(x['params'])):
        ratio = BASELINE_PARAMS / int(r['params'])
        label = f"Mapping ({r['mode']} z={r['latent_dim']})"
        print(f'{label:<20} {int(r["params"]):>10,} {float(r["test_acc"]):>9.2f}% '
              f'{ratio:>14.1f}x')


if __name__ == '__main__':
    main()
