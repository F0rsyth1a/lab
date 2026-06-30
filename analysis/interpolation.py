import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, 'outputs', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from models.mapping import MappingNet, LinearMapping
from models.cnn_fixedconv import CNNFixedConv
from train.train_baseline import get_dataloaders


def evaluate_at_z(cnn, mapping, z_value, loader, device):
    """Evaluate accuracy for a specific z value (1D tensor of same shape as mapping.z)."""
    correct, total = 0, 0
    with torch.no_grad():
        fc2_w, fc2_b = mapping()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = cnn(images, fc2_w, fc2_b)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def interpolate(cnn, mapping, loader, device, alphas):
    z_orig = mapping.z.data.clone()
    results = []
    for alpha in alphas:
        z_new = z_orig * alpha
        mapping.z.data.copy_(z_new)
        acc = evaluate_at_z(cnn, mapping, mapping.z, loader, device)
        results.append(acc)
    mapping.z.data.copy_(z_orig)
    return results


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    baseline_path = os.path.join(BASE_DIR, 'outputs', 'checkpoints', 'baseline.pth')
    cnn = CNNFixedConv(baseline_path).to(device)
    _, test_loader = get_dataloaders(os.path.join(BASE_DIR, 'data'), batch_size=1024)

    alphas = np.linspace(0.0, 1.0, 21)
    ckpt_dir = os.path.join(BASE_DIR, 'outputs', 'checkpoints')

    configs = [
        ('MLP z=32', MappingNet, dict(latent_dim=32, hidden_dim=128), 'mapping_mlp_z32.pth'),
        ('Linear z=8', LinearMapping, dict(latent_dim=8), 'mapping_linear_z8.pth'),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    all_results = {}

    for label, cls, kwargs, ckpt_name in configs:
        mapping = cls(**kwargs).to(device)
        mapping.load_state_dict(torch.load(os.path.join(ckpt_dir, ckpt_name), map_location=device))
        mapping.eval()

        accs = interpolate(cnn, mapping, test_loader, device, alphas)
        all_results[label] = accs
        ax.plot(alphas, accs, 'o-', markersize=4, linewidth=2, label=label)
        ax.annotate(f'{accs[-1]:.2f}%', (1.0, accs[-1]),
                     textcoords='offset points', xytext=(8, 0), fontsize=8)

    ax.set_xlabel('Interpolation coefficient (z = z_learned)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Figure 5: Latent Vector Interpolation\n(z_learned → 0)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim(-0.02, 1.05)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, 'interpolation.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')

    print(f'\n{"Alpha":>8}  {"MLP z=32":>10}  {"Linear z=8":>12}')
    print('-' * 36)
    for i, a in enumerate(alphas):
        print(f'{a:>8.2f}  {all_results["MLP z=32"][i]:>9.2f}%  {all_results["Linear z=8"][i]:>11.2f}%')


if __name__ == '__main__':
    main()
