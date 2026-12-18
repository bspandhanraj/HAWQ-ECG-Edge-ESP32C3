"""
Train the FP32 Baseline 1D-CNN Model (Section III.C & V.A).
Uses Adam optimizer and Cross-Entropy loss over 25 epochs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import ECG1DCNN


def load_dataloaders(data_dir: Path, batch_size: int = 64):
    npz = np.load(data_dir / "mitbih_processed.npz")
    X_train = torch.from_numpy(npz["X_train"]).float().unsqueeze(1)
    y_train = torch.from_numpy(npz["y_train"]).long()
    X_test = torch.from_numpy(npz["X_test"]).float().unsqueeze(1)
    y_test = torch.from_numpy(npz["y_test"]).long()

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
    return 100.0 * correct / max(1, total)


def main():
    parser = argparse.ArgumentParser(description="Train FP32 1D-CNN ECG Classifier")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = load_dataloaders(args.data_dir, args.batch_size)
    model = ECG1DCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    history = {"train_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate_accuracy(model, test_loader, device)
        history["train_loss"].append(epoch_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch:02d}/{args.epochs}] | Train Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.out_dir / "best_fp32.pt")

    (args.out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. Best FP32 Validation Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
