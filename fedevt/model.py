"""The two-layer temporal backbone and four-term objective from semester seven."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 10
HIDDEN = 80
LATENT = 80


class Encoder(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.lstm = nn.LSTM(
            features, HIDDEN, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2
        )
        self.attention = nn.Sequential(
            nn.Linear(2 * HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1)
        )
        self.projection = nn.Linear(2 * HIDDEN, LATENT)
        self.norm = nn.LayerNorm(LATENT)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != WINDOW:
            raise ValueError("Expected [batch, 10, features]")
        h, _ = self.lstm(x)
        weights = self.attention(h).softmax(dim=1)
        z = self.norm(self.projection((h * weights).sum(1)))
        return z, weights.squeeze(-1)


class LocalHeads(nn.Module):
    """The decoder and class vocabulary stay with their site."""

    def __init__(self, features: int, classes: int):
        super().__init__()
        if classes < 2:
            raise ValueError("Prototype uncertainty requires at least two known local classes")
        self.project = nn.Linear(LATENT, HIDDEN)
        self.decoder = nn.LSTM(HIDDEN, HIDDEN, num_layers=2, batch_first=True, dropout=0.2)
        self.output = nn.Linear(HIDDEN, features)
        self.prototypes = nn.Parameter(torch.empty(classes, LATENT))
        nn.init.orthogonal_(self.prototypes)

    def forward(self, z):
        sequence = self.project(z).unsqueeze(1).expand(-1, WINDOW, -1)
        decoded, _ = self.decoder(sequence)
        distances = (z[:, None, :] - self.prototypes).square().sum(-1).add(1e-7).sqrt()
        return self.output(decoded), -distances / 0.30


def objective(x, y, z, reconstruction, logits, prototypes):
    """Local reference is always index 0. A batch without it has zero decoder loss."""
    mask = (y == 0).to(x.dtype)
    error = F.smooth_l1_loss(reconstruction, x, reduction="none").mean((1, 2))
    rec = (error * mask).sum() / mask.sum().clamp_min(1)
    cls = F.cross_entropy(logits, y, label_smoothing=0.03)
    # Pairwise upper triangle, computed explicitly for device portability.
    pairs = torch.triu_indices(len(prototypes), len(prototypes), 1, device=x.device)
    delta = prototypes[pairs[0]] - prototypes[pairs[1]]
    sep = F.relu(2.8 - torch.linalg.vector_norm(delta, dim=1)).square().mean()
    compact = (z - prototypes[y]).square().sum(-1).mean()
    return 1.2 * cls + 1.2 * rec + 0.03 * sep + 0.02 * compact


def signals(encoder, heads, x):
    z, _ = encoder(x)
    reconstruction, logits = heads(z)
    error = (x - reconstruction).square().mean((1, 2))
    uncertainty = 1 - logits.softmax(1).amax(1)
    return torch.stack((error, uncertainty), 1), logits.argmax(1)
