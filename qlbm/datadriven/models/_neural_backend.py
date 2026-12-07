"""Optional PyTorch architectures, imported only when a neural model is fitted.

SIREN uses sine activations and frequency-aware initialization. Hash encoding
uses trainable multiresolution grids and bilinear interpolation, following the
Instant NGP representation rather than its fused CUDA implementation. The
adaptive network uses SAND's cumulative residual tails, including multiplicative
later tails. All architectures here are 2D adaptations.
"""

import math

import torch
from torch import nn


class SineLayer(nn.Module):
    """Frequency scaled sine layer with SIREN initialization."""

    def __init__(self, inputs, outputs, omega, first=False):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)
        self.omega = omega
        bound = 1 / inputs if first else math.sqrt(6 / inputs) / omega
        with torch.no_grad():
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        """Evaluate the periodic activation."""
        return torch.sin(self.omega * self.linear(x))


class SirenNetwork(nn.Module):
    """Sine hidden layers followed by a linear field output."""

    def __init__(self, width, depth, omega):
        super().__init__()
        layers = [SineLayer(2, width, omega, first=True)]
        layers.extend(SineLayer(width, width, omega) for _ in range(depth - 1))
        output = nn.Linear(width, 1)
        with torch.no_grad():
            output.weight.uniform_(
                -math.sqrt(6 / width) / omega, math.sqrt(6 / width) / omega
            )
        self.network = nn.Sequential(*layers, output)

    def forward(self, x):
        """Return one scalar per coordinate."""
        return self.network(x).squeeze(-1)


class DistanceNetwork(nn.Module):
    """Smooth coordinate MLP for a signed distance teacher."""

    def __init__(self, width, depth):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.extend([nn.Linear(2 if i == 0 else width, width), nn.Tanh()])
        self.network = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        """Return a signed field value."""
        return self.network(x).squeeze(-1)


class HashEncoding2D(nn.Module):
    """Trainable multiresolution hash grids on the closed unit square."""

    corners: torch.Tensor

    def __init__(self, levels, features, table_size, base_resolution, max_resolution):
        super().__init__()
        self.resolutions = [
            int(
                math.floor(
                    base_resolution
                    * (max_resolution / base_resolution) ** (i / max(1, levels - 1))
                )
            )
            for i in range(levels)
        ]
        self.tables = nn.ModuleList(
            [
                nn.Embedding(min(table_size, (r + 1) ** 2), features)
                for r in self.resolutions
            ]
        )
        for table in self.tables:
            assert isinstance(table, nn.Embedding)
            nn.init.uniform_(table.weight, -1e-4, 1e-4)
        self.register_buffer(
            "corners", torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.long)
        )

    def indices(self, vertices, resolution, size):
        """Use collision-free indexing when possible, spatial hashing otherwise."""
        if (resolution + 1) ** 2 <= size:
            return vertices[..., 0] * (resolution + 1) + vertices[..., 1]
        return torch.bitwise_xor(vertices[..., 0], vertices[..., 1] * 2654435761) % size

    def forward(self, x):
        """Interpolate four vertex features per level, including domain endpoints."""
        outputs = []
        for resolution, table in zip(self.resolutions, self.tables):
            assert isinstance(table, nn.Embedding)
            scaled = x * resolution
            base = torch.floor(scaled).long().clamp(0, resolution - 1)
            fraction = scaled - base
            vertices = base[:, None, :] + self.corners
            weights = torch.where(
                self.corners[None, :, :] == 1,
                fraction[:, None, :],
                1 - fraction[:, None, :],
            ).prod(dim=-1)
            values = table(self.indices(vertices, resolution, table.num_embeddings))
            outputs.append((values * weights[..., None]).sum(dim=1))
        return torch.cat(outputs, dim=1)


class HashGridNetwork(nn.Module):
    """Hash encoded coordinates and a small ReLU decoder."""

    def __init__(self, width, depth, **encoding):
        super().__init__()
        self.encoding = HashEncoding2D(**encoding)
        inputs = encoding["levels"] * encoding["features"]
        layers = []
        for i in range(depth):
            layers.extend([nn.Linear(inputs if i == 0 else width, width), nn.ReLU()])
        self.decoder = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        """Map normalized coordinates to a scalar occupancy/distance field."""
        return self.decoder(self.encoding((x + 1) / 2)).squeeze(-1)


class AdaptiveDepthNetwork(nn.Module):
    """SAND style cumulative tails with multiplicative residuals after layer one."""

    def __init__(self, width, depth):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(2 if i == 0 else width, width) for i in range(depth)]
        )
        self.tails = nn.ModuleList(
            [nn.Linear(width, 1 if i == 0 else 2) for i in range(depth)]
        )

    def forward(self, x, depth=None, all_outputs=False):
        """Stop at a chosen depth, return all cumulative tails during training."""
        outputs = []
        total = x.new_zeros(len(x))
        for layer, tail in zip(list(self.layers)[:depth], list(self.tails)[:depth]):
            x = torch.tanh(layer(x))
            values = tail(x)
            total = total + (
                values[:, 0] if values.shape[1] == 1 else values[:, 0] * values[:, 1]
            )
            outputs.append(total)
        return torch.stack(outputs, dim=1) if all_outputs else total
