"""
Clinical Evaluation & Publication Figure Generator (Section V.A & V.B).
Computes per-class Precision, Recall, F1-score, Confusion Matrix, and HAWQ sensitivity plot.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from data_preprocessing import CLASS_NAMES
from model import ECG1DCNN


@torch.no_grad()
def predict_all(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true, y_pred = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        preds = model(xb).argmax(dim=1).cpu().numpy()
        y_pred.append(preds)
        y_true.append(yb.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def plot_confusion_matrix(y_true, y_pred, out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.title("ECG Arrhythmia Confusion Matrix (AAMI 5-Class)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_hawq_allocation(sensitivity_json: Path, out_path: Path):
    data = json.loads(sensitivity_json.read_text(encoding="utf-8"))
    items = sorted(data.items(), key=lambda kv: kv[1]["normalized_sensitivity"], reverse=True)
    labels = [k.replace(".weight", "") for k, _ in items]
    traces = [v["normalized_sensitivity"] for _, v in items]
    bits = [v["assigned_bits"] for _, v in items]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    ax1.bar(x, traces, color="#4C72B0", alpha=0.85, label="Normalized Hessian Trace")
    ax1.set_yscale("log")
    ax1.set_ylabel("Normalized Hessian Trace (log scale)", color="#4C72B0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_xlabel("1D-CNN Layers (Sorted by Sensitivity)")

    ax2 = ax1.twinx()
    ax2.plot(x, bits, color="#DD8452", marker="o", linewidth=2, label="Assigned Precision (Bits)")
    ax2.set_ylabel("Assigned Precision (Bits)", color="#DD8452")
    ax2.set_yticks([2, 4, 8])
    ax2.set_ylim(1, 9.5)

    plt.title("HAWQ Layer-Wise Hessian Sensitivity & Mixed-Precision Allocation")
    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate ECG Model and Plot Figures")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sensitivity_json", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(args.data_dir / "mitbih_processed.npz")
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(npz["X_test"]).float().unsqueeze(1),
            torch.from_numpy(npz["y_test"]).long(),
        ),
        batch_size=64,
        shuffle=False,
    )

    model = ECG1DCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    y_true, y_pred = predict_all(model, loader, device)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("
Class-Wise Clinical Performance Report:
")
    print(report)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_confusion_matrix(y_true, y_pred, args.out_dir / "confusion_matrix.png")

    if args.sensitivity_json and args.sensitivity_json.exists():
        plot_hawq_allocation(args.sensitivity_json, args.out_dir / "hawq_allocation.png")

    print(f"Saved evaluation artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
