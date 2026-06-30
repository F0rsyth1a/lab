import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.cnn import CNN
from models.mapping import MappingNet, LinearMapping
from train.train_baseline import train_baseline
from train.train_mapping import train_mapping
from utils.logger import MetricsLogger
from utils.plot import plot_training_curves, plot_comparison, plot_ablation_latent_dim


def ensure_baseline(base_dir):
    baseline_path = os.path.join(base_dir, 'outputs', 'checkpoints', 'baseline.pth')
    if os.path.exists(baseline_path):
        print(f"[OK] Baseline checkpoint found: {baseline_path}")
        return baseline_path
    print("[INFO] No baseline found, training baseline CNN...")
    _, records = train_baseline(
        data_dir=os.path.join(base_dir, 'data'),
        save_dir=os.path.join(base_dir, 'outputs', 'checkpoints'),
        epochs=10,
    )
    with open(os.path.join(base_dir, 'outputs', 'logs', 'baseline.csv'), 'w') as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_acc', 'test_acc'])
        writer.writeheader()
        writer.writerows(records)
    plot_training_curves(records, os.path.join(base_dir, 'outputs', 'figures'))
    print("[OK] Baseline training done.")
    return baseline_path


def run_single_mapping(baseline_path, base_dir, latent_dim, hidden_dim, use_linear, epochs=30):
    mapping, records = train_mapping(
        baseline_path=baseline_path,
        data_dir=os.path.join(base_dir, 'data'),
        save_dir=os.path.join(base_dir, 'outputs', 'checkpoints'),
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        use_linear=use_linear,
        epochs=epochs,
    )
    prefix = 'linear' if use_linear else 'mlp'
    csv_logger = MetricsLogger(os.path.join(base_dir, 'outputs', 'logs'))
    csv_logger.records = records
    csv_logger.save(f'mapping_{prefix}_z{latent_dim}.csv')
    final = records[-1]
    return {
        'latent_dim': latent_dim,
        'mode': 'Linear' if use_linear else 'MLP',
        'params': mapping.count_params(),
        'train_acc': final['train_acc'],
        'test_acc': final['test_acc'],
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. Ensure baseline exists
    baseline_path = ensure_baseline(base_dir)

    # 2. Train default mapping (MLP, z=32)
    print("\n" + "=" * 60)
    print("  Mapping Network Training (MLP, z=32)")
    print("=" * 60)
    mapping, mapping_records = train_mapping(
        baseline_path=baseline_path,
        data_dir=os.path.join(base_dir, 'data'),
        save_dir=os.path.join(base_dir, 'outputs', 'checkpoints'),
        latent_dim=32,
        hidden_dim=128,
        use_linear=False,
        epochs=30,
    )
    csv_logger = MetricsLogger(os.path.join(base_dir, 'outputs', 'logs'))
    csv_logger.records = mapping_records
    csv_logger.save('mapping_mlp_z32.csv')
    plot_comparison(
        _load_baseline_records(base_dir), mapping_records,
        os.path.join(base_dir, 'outputs', 'figures'),
        label='Mapping MLP z=32',
    )

    # 3. Ablation: latent dim [8, 32, 128] for both MLP and Linear
    print("\n" + "=" * 60)
    print("  Ablation Study: Latent Dimension")
    print("=" * 60)

    ablation_results = []
    for z_dim in [8, 32, 128]:
        for use_linear, mode_name in [(False, 'MLP'), (True, 'Linear')]:
            print(f"\n--- {mode_name}, z={z_dim} ---")
            result = run_single_mapping(baseline_path, base_dir, z_dim, 128, use_linear, epochs=30)
            ablation_results.append(result)

    # 4. Print summary tables
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)

    baseline_params = CNN().count_params()
    _print_table(baseline_params, ablation_results, base_dir)

    # 5. Save ablation CSV
    ablation_csv = os.path.join(base_dir, 'outputs', 'logs', 'ablation_results.csv')
    with open(ablation_csv, 'w', newline='') as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=['latent_dim', 'mode', 'params', 'train_acc', 'test_acc'])
        writer.writeheader()
        writer.writerows(ablation_results)
    print(f'\nSaved: {ablation_csv}')

    # 6. Plot ablation figures
    for mode in ['MLP', 'Linear']:
        subset = [r for r in ablation_results if r['mode'] == mode]
        plot_ablation_latent_dim(subset, os.path.join(base_dir, 'outputs', 'figures'),
                                 f'ablation_{mode.lower()}.png')
        print(f'Saved: outputs/figures/ablation_{mode.lower()}.png')


def _load_baseline_records(base_dir):
    logs_dir = os.path.join(base_dir, 'outputs', 'logs')
    candidates = []
    for f in os.listdir(logs_dir):
        if f.startswith('metrics_') and f.endswith('.csv'):
            candidates.append(f)
    csv_path = os.path.join(logs_dir, 'baseline.csv')
    if not os.path.exists(csv_path) and candidates:
        candidates.sort(reverse=True)
        csv_path = os.path.join(logs_dir, candidates[0])
    records = []
    if os.path.exists(csv_path):
        import csv
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                records.append({
                    'epoch': int(row['epoch']),
                    'train_loss': float(row['train_loss']),
                    'train_acc': float(row['train_acc']),
                    'test_acc': float(row['test_acc']),
                })
    return records


def _print_table(baseline_params, results, base_dir):
    bl_records = _load_baseline_records(base_dir)
    bl_train_acc = bl_records[-1]['train_acc'] if bl_records else 0
    bl_test_acc = bl_records[-1]['test_acc'] if bl_records else 0

    print(f"\n{'='*72}")
    print(f"{'Model':<22} {'Params':>10} {'Train Acc':>12} {'Test Acc':>10} {'Gap':>8}")
    print(f"{'-'*72}")
    print(f"{'CNN baseline':<22} {baseline_params:>10,} {bl_train_acc:>10.2f}% {bl_test_acc:>9.2f}% "
          f"{bl_train_acc - bl_test_acc:>7.2f}%")
    for r in results:
        gap = r['train_acc'] - r['test_acc']
        label = f"Mapping ({r['mode']} z={r['latent_dim']})"
        print(f"{label:<22} {r['params']:>10,} {r['train_acc']:>10.2f}% {r['test_acc']:>9.2f}% {gap:>7.2f}%")
    print(f"{'='*72}")


if __name__ == '__main__':
    main()
