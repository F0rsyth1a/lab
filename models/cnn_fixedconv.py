import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNFixedConv(nn.Module):
    def __init__(self, baseline_path, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.fc1 = nn.Linear(32 * 5 * 5, 128)

        state = torch.load(baseline_path, map_location='cpu')
        self.load_state_dict(
            {k: v for k, v in state.items() if k.startswith('conv1') or k.startswith('conv2') or k.startswith('fc1')},
            strict=False,
        )

        for p in self.parameters():
            p.requires_grad_(False)

        self.eval()

    def forward(self, x, fc2_weight, fc2_bias):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.linear(x, fc2_weight, fc2_bias)
        return x
