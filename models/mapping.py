import torch
import torch.nn as nn


class MappingNet(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=128, output_dim=1290):
        super().__init__()
        self.z = nn.Parameter(torch.randn(latent_dim) * 0.1)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.latent_dim = latent_dim
        self.output_dim = output_dim

    def forward(self):
        theta = self.mlp(self.z)
        fc2_weight = theta[:1280].view(10, 128)
        fc2_bias = theta[1280:1290]
        return fc2_weight, fc2_bias

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def latent_norm(self):
        return self.z.norm().item()


class LinearMapping(nn.Module):
    def __init__(self, latent_dim=32, output_dim=1290):
        super().__init__()
        self.z = nn.Parameter(torch.randn(latent_dim) * 0.1)
        self.linear = nn.Linear(latent_dim, output_dim)
        self.latent_dim = latent_dim
        self.output_dim = output_dim

    def forward(self):
        theta = self.linear(self.z)
        fc2_weight = theta[:1280].view(10, 128)
        fc2_bias = theta[1280:1290]
        return fc2_weight, fc2_bias

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def latent_norm(self):
        return self.z.norm().item()
