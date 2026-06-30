import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn import CNN
from utils.logger import MetricsLogger


def get_dataloaders(data_dir, batch_size=256, num_workers=0):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def train_baseline(
    data_dir='./data',
    save_dir='./outputs/checkpoints',
    epochs=10,
    lr=0.001,
    batch_size=256,
    device=None,
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader = get_dataloaders(data_dir, batch_size=batch_size)
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    logger = MetricsLogger(os.path.join(os.path.dirname(save_dir), 'logs'))
    best_acc = 0.0

    print(f"Device: {device}")
    print(f"Params: {model.count_params():,}")
    print(f"Epochs: {epochs}, LR: {lr}, Batch: {batch_size}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        test_acc = evaluate(model, test_loader, device)

        logger.log(epoch, train_loss, train_acc, test_acc)
        print(f"Epoch {epoch:>3}:  Loss={train_loss:.4f}  Train Acc={train_acc:.2f}%  Test Acc={test_acc:.2f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_dir, 'baseline.pth'))

    logger.save('baseline.csv')
    print(f"\nBest Test Accuracy: {best_acc:.2f}%")
    return model, logger.records
