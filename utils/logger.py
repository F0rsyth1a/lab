import csv
import os
from datetime import datetime


class MetricsLogger:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.records = []

    def log(self, epoch, train_loss, train_acc, test_acc):
        self.records.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 4),
            'test_acc': round(test_acc, 4),
        })

    def save(self, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'metrics_{timestamp}.csv'
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_acc', 'test_acc'])
            writer.writeheader()
            writer.writerows(self.records)
        return filepath

    @staticmethod
    def format_table(records):
        header = f"{'Epoch':>6}  {'Train Loss':>12}  {'Train Acc':>10}  {'Test Acc':>9}"
        lines = [header, '-' * len(header)]
        for r in records:
            lines.append(
                f"{r['epoch']:>6}  {r['train_loss']:>12.6f}  {r['train_acc']:>9.2f}%  {r['test_acc']:>8.2f}%"
            )
        return '\n'.join(lines)
