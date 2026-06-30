import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_fixedconv import CNNFixedConv
from models.mapping import MappingNet, LinearMapping
from train.train_baseline import get_dataloaders
from utils.logger import MetricsLogger


def evaluate_fixedconv(cnn, mapping, loader, device):
    cnn.eval()
    mapping.eval()
    correct, total = 0, 0
    with torch.no_grad():
        fc2_weight, fc2_bias = mapping()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = cnn(images, fc2_weight, fc2_bias)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def train_mapping(
    baseline_path,
    data_dir='./data',
    save_dir='./outputs/checkpoints',
    latent_dim=32,
    hidden_dim=128,
    use_linear=False,
    epochs=30,
    lr=0.001,
    batch_size=256,
    device=None,
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader = get_dataloaders(data_dir, batch_size=batch_size)

    cnn = CNNFixedConv(baseline_path).to(device)

    if use_linear:
        mapping = LinearMapping(latent_dim=latent_dim).to(device)
        model_name = f'mapping_linear_z{latent_dim}'
    else:
        mapping = MappingNet(latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
        model_name = f'mapping_mlp_z{latent_dim}'

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(mapping.parameters(), lr=lr)

    logger = MetricsLogger(os.path.join(os.path.dirname(save_dir), 'logs'))
    best_acc = 0.0

    print(f"Device: {device}")
    print(f"Mode: {'Linear' if use_linear else 'MLP'}")
    print(f"Latent dim: {latent_dim}, Hidden: {hidden_dim}, Output dim: {mapping.output_dim}")
    print(f"Trainable params (mapping): {mapping.count_params():,}")
    print(f"Epochs: {epochs}, LR: {lr}\n")

    for epoch in range(1, epochs + 1):
        cnn.eval()
        mapping.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            fc2_weight, fc2_bias = mapping()
            outputs = cnn(images, fc2_weight, fc2_bias)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        test_acc = evaluate_fixedconv(cnn, mapping, test_loader, device)
        z_norm = mapping.latent_norm()

        logger.log(epoch, train_loss, train_acc, test_acc)
        print(f"Epoch {epoch:>3}:  Loss={train_loss:.4f}  "
              f"Train Acc={train_acc:.2f}%  Test Acc={test_acc:.2f}%  |z|={z_norm:.2f}")

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(save_dir, exist_ok=True)
            torch.save(mapping.state_dict(), os.path.join(save_dir, f'{model_name}.pth'))

    print(f"\nBest Test Accuracy: {best_acc:.2f}%")
    return mapping, logger.records
