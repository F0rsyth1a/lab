import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.mapping import MappingNet, LinearMapping

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(BASE_DIR, 'outputs', 'checkpoints')
FIG_DIR = os.path.join(BASE_DIR, 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

CONFIGS = {
    'baseline': None,
    'MLP z=8':   ('mapping_mlp_z8.pth',    MappingNet,  dict(latent_dim=8,   hidden_dim=128)),
    'MLP z=32':  ('mapping_mlp_z32.pth',   MappingNet,  dict(latent_dim=32,  hidden_dim=128)),
    'MLP z=128': ('mapping_mlp_z128.pth',  MappingNet,  dict(latent_dim=128, hidden_dim=128)),
    'Linear z=8':   ('mapping_linear_z8.pth',  LinearMapping, dict(latent_dim=8)),
    'Linear z=32':  ('mapping_linear_z32.pth', LinearMapping, dict(latent_dim=32)),
    'Linear z=128': ('mapping_linear_z128.pth', LinearMapping, dict(latent_dim=128)),
}


def load_baseline_fc2():
    state = torch.load(os.path.join(CKPT_DIR, 'baseline.pth'), map_location='cpu')
    return state['fc2.weight'].numpy(), state['fc2.bias'].numpy()


def load_mapping_fc2(ckpt_name, cls, kwargs):
    model = cls(**kwargs)
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, ckpt_name), map_location='cpu'))
    model.eval()
    with torch.no_grad():
        w, b = model()
    return w.numpy(), b.numpy()


def main():
    baseline_w, baseline_b = load_baseline_fc2()

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    ax = axes[0]
    ax.hist(baseline_w.flatten(), bins=50, color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.3)
    ax.set_title('Baseline FC2 weight (trained)', fontsize=9)
    ax.set_xlabel('Weight value')
    ax.set_ylabel('Count')

    stats = [('Baseline', '—', baseline_w.mean(), baseline_w.std(), baseline_w.min(), baseline_w.max(),
              np.linalg.norm(baseline_w.flatten()))]

    for idx, (label, (ckpt, cls, kwargs)) in enumerate([(k, v) for k, v in CONFIGS.items() if v is not None]):
        w, b = load_mapping_fc2(ckpt, cls, kwargs)
        ax = axes[idx + 1]
        ax.hist(w.flatten(), bins=50, color='coral', alpha=0.7, edgecolor='black', linewidth=0.3)
        ax.set_title(f'{label} FC2 weight (generated)', fontsize=9)
        ax.set_xlabel('Weight value')
        if idx == 0:
            ax.set_ylabel('Count')
        stats.append((label, f'{w.size:,}', w.mean(), w.std(), w.min(), w.max(),
                       np.linalg.norm(w.flatten())))

    for ax in axes[len(stats):]:
        ax.axis('off')

    plt.suptitle('Figure 3: FC2 Weight Distribution — Trained vs Generated', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(FIG_DIR, 'weight_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

    print(f"\n{'Model':<18} {'Values':>8} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'L2 norm':>10}")
    print('-' * 80)
    for label, n, mean, std, vmin, vmax, l2 in stats:
        print(f'{label:<18} {n:>8} {mean:>10.4f} {std:>10.4f} {vmin:>10.4f} {vmax:>10.4f} {l2:>10.2f}')

    l2_bl = stats[0][-1]
    print(f"\nL2 distance from baseline FC2:")
    for label, _, _, _, _, _, l2 in stats[1:]:
        print(f'  {label:<18}: {np.linalg.norm(baseline_w.flatten() - l2):.3f} (relative to |baseline|={l2_bl:.2f})')


if __name__ == '__main__':
    main()
