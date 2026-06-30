import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_training_curves(records, save_dir, filename='training_curves.png'):
    os.makedirs(save_dir, exist_ok=True)
    epochs = [r['epoch'] for r in records]
    train_loss = [r['train_loss'] for r in records]
    train_acc = [r['train_acc'] for r in records]
    test_acc = [r['test_acc'] for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, 'b-', marker='o', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_acc, 'b-', marker='o', markersize=4, label='Train')
    ax2.plot(epochs, test_acc, 'r-', marker='s', markersize=4, label='Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    return filepath


def plot_comparison(baseline_records, mapping_records, save_dir, label='Mapping', filename='comparison.png'):
    os.makedirs(save_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    b_epochs = [r['epoch'] for r in baseline_records]
    m_epochs = [r['epoch'] for r in mapping_records]

    ax1.plot(b_epochs, [r['train_loss'] for r in baseline_records], 'b-', marker='o', markersize=3, label='Baseline')
    ax1.plot(m_epochs, [r['train_loss'] for r in mapping_records], 'r-', marker='o', markersize=3, label=label)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss: Baseline vs Mapping')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(b_epochs, [r['test_acc'] for r in baseline_records], 'b-', marker='s', markersize=3, label='Baseline Test')
    ax2.plot(m_epochs, [r['test_acc'] for r in mapping_records], 'r-', marker='s', markersize=3, label=f'{label} Test')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Test Accuracy: Baseline vs Mapping')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    return filepath


def plot_ablation_latent_dim(results, save_dir, filename='ablation_latent_dim.png'):
    os.makedirs(save_dir, exist_ok=True)
    dims = [r['latent_dim'] for r in results]
    test_accs = [r['test_acc'] for r in results]
    trainable = [r['params'] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(dims, test_accs, 'o-', color='#2196F3', markersize=8, linewidth=2)
    ax1.set_xlabel('Latent Dimension')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Latent Dim vs Accuracy')
    ax1.grid(True, alpha=0.3)
    for d, a in zip(dims, test_accs):
        ax1.annotate(f'{a:.1f}', (d, a), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=8)

    ax2.bar(range(len(dims)), trainable, color='#4CAF50')
    ax2.set_xticks(range(len(dims)))
    ax2.set_xticklabels([str(d) for d in dims])
    ax2.set_xlabel('Latent Dimension')
    ax2.set_ylabel('Trainable Params')
    ax2.set_title('Latent Dim vs Params')
    for i, v in enumerate(trainable):
        ax2.text(i, v + max(trainable) * 0.02, f'{v:,}', ha='center', fontsize=8)

    plt.tight_layout()
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=150)
    plt.close()
    return filepath
