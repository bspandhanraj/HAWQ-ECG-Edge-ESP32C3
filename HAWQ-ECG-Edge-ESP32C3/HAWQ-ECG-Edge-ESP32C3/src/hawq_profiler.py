"""
Hessian-Aware Automated Quantization (HAWQ) Layer Sensitivity Profiler (Section III.D).

Implements Equations (1)-(5) from the paper:
  - Hessian-Vector Product (HVP): H v = grad_W (g^T v)
  - Hutchinson's Randomized Trace Estimator with Rademacher vectors v in {-1, +1}^N
  - Normalized Layer-Wise Average Sensitivity: Omega_bar_i = (1 / (N_i * m)) * sum_j v_j^T H_i v_j
  - Automated bit-width assignment (8-bit for sensitive layers, 4-bit / 2-bit for robust layers)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import ECG1DCNN, get_quantizable_layer_names


def compute_layer_hessian_traces(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_samples: int = 50,
    max_batches: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Estimate normalized Hessian trace per Conv1d/Linear weight tensor via Hutchinson's algorithm."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    target_names = set(get_quantizable_layer_names(model))
    named_params = [(n, p) for n, p in model.named_parameters() if n in target_names and p.requires_grad]
    params = [p for _, p in named_params]

    trace_accum = {n: 0.0 for n, _ in named_params}
    batches_used = 0

    for xb, yb in loader:
        if batches_used >= max_batches:
            break
        xb, yb = xb.to(device), yb.to(device)

        model.zero_grad()
        loss = criterion(model(xb), yb)
        grads = torch.autograd.grad(loss, params, create_graph=True)

        for _ in range(num_samples):
            # Rademacher random vectors v_i in {-1, +1}
            v_list = [torch.randint_like(p, high=2).float().mul_(2.0).sub_(1.0) for p in params]
            hv_list = torch.autograd.grad(
                grads, params, grad_outputs=v_list, retain_graph=True, only_inputs=True
            )
            for (name, _), v, hv in zip(named_params, v_list, hv_list):
                trace_accum[name] += torch.sum(v * hv).item()

        batches_used += 1

    results = {}
    for name, p in named_params:
        n_params = p.numel()
        avg_trace = trace_accum[name] / max(1, num_samples * batches_used)
        normalized_sensitivity = abs(avg_trace) / n_params
        results[name] = {
            "param_count": n_params,
            "raw_trace": avg_trace,
            "normalized_sensitivity": normalized_sensitivity,
        }
    return results


def assign_mixed_precision_bits(sensitivity_map: Dict[str, Dict[str, float]]) -> Dict[str, Dict]:
    """
    Assign 8-bit, 4-bit, or 2-bit precision ranked by normalized Hessian trace.
    Top-sensitivity layers (early convolutions) receive 8-bit; mid-tier receive 4-bit;
    lowest-sensitivity bulky dense layer receives 2-bit.
    """
    ranked: List[str] = sorted(
        sensitivity_map.keys(),
        key=lambda k: sensitivity_map[k]["normalized_sensitivity"],
        reverse=True,
    )
    n = len(ranked)
    for rank_idx, layer_name in enumerate(ranked):
        if rank_idx < max(1, int(np.ceil(0.4 * n))):
            bits = 8
        elif rank_idx < n - 1:
            bits = 4
        else:
            bits = 2
        sensitivity_map[layer_name]["assigned_bits"] = bits
    return sensitivity_map


def main():
    parser = argparse.ArgumentParser(description="HAWQ Second-Order Sensitivity Profiler")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--num_hutchinson_samples", type=int, default=50)
    parser.add_argument("--max_batches", type=int, default=8)
    parser.add_argument("--out_json", type=Path, default=Path("outputs/hawq_sensitivity.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(args.data_dir / "mitbih_processed.npz")
    X_train = torch.from_numpy(npz["X_train"]).float().unsqueeze(1)
    y_train = torch.from_numpy(npz["y_train"]).long()
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

    model = ECG1DCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    sensitivity = compute_layer_hessian_traces(
        model, loader, device,
        num_samples=args.num_hutchinson_samples,
        max_batches=args.max_batches,
    )
    sensitivity = assign_mixed_precision_bits(sensitivity)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")

    print("\nLayer-Wise HAWQ Sensitivity & Bit Allocation:")
    print(f"{'Layer Name':<24} | {'Params':>9} | {'Norm Trace':>12} | {'Bits':>4}")
    print("-" * 58)
    for name, info in sorted(
        sensitivity.items(), key=lambda kv: kv[1]["normalized_sensitivity"], reverse=True
    ):
        print(
            f"{name:<24} | {info['param_count']:>9,} | "
            f"{info['normalized_sensitivity']:>12.6f} | {info['assigned_bits']:>3}-bit"
        )
    print(f"\nSaved sensitivity report to {args.out_json}")


if __name__ == "__main__":
    main()
