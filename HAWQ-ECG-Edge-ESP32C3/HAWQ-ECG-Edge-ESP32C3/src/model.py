"""
Baseline 1D-CNN Architecture for ECG Arrhythmia Classification (Section III.C).

Layer naming intentionally preserves the exact module keys profiled in Table II and Table V:
  - features.0.weight  (Conv1d: 1 -> 16, kernel=7)
  - features.4.weight  (Conv1d: 16 -> 32, kernel=5)
  - features.8.weight  (Conv1d: 32 -> 64, kernel=3)
  - classifier.0.weight (Linear: flattened -> hidden_dim)
  - classifier.4.weight (Linear: hidden_dim -> 5 AAMI classes)
"""

import torch
import torch.nn as nn


class ECG1DCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        input_length: int = 300,
        hidden_dim: int = 128,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: features.0 .. features.3
            nn.Conv1d(in_channels, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Block 2: features.4 .. features.7
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Block 3: features.8 .. features.11
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        # Compute flattened feature size dynamically for any input_length
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_length)
            flat_dim = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            # classifier.0
            nn.Linear(flat_dim, hidden_dim),
            # classifier.1
            nn.BatchNorm1d(hidden_dim),
            # classifier.2
            nn.ReLU(inplace=True),
            # classifier.3
            nn.Dropout(p=dropout),
            # classifier.4
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, L) or (B, 1, L)
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def get_quantizable_layer_names(model: nn.Module):
    """Return parameter names of all Conv1d and Linear weights."""
    names = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear)):
            names.append(f"{mod_name}.weight")
    return names


if __name__ == "__main__":
    net = ECG1DCNN()
    x = torch.randn(4, 1, 300)
    y = net(x)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"Output shape: {tuple(y.shape)} | Total parameters: {total_params:,}")
    print("Quantizable layers:", get_quantizable_layer_names(net))
