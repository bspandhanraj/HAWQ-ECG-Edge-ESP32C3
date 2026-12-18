"""
Symmetric Mixed-Precision Quantization & Sub-Byte Bit-Packing (Section III.E & IV.C).

- Symmetric quantization per layer:
    q = clamp(round(w / S), -2^(b-1), 2^(b-1) - 1), where S = max(|w|) / (2^(b-1) - 1)
- Sub-byte bit-packing into byte-addressable INT8 containers:
    * 2-bit: 4 weights packed per uint8/int8 byte
    * 4-bit: 2 weights packed per uint8/int8 byte
    * 8-bit: 1 weight per int8 byte
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import ECG1DCNN


def symmetric_quantize_tensor(w: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Return (dequantized_fp32_sim, integer_weights_int8, scale_factor)."""
    qmin = -(2 ** (bits - 1))
    qmax = (2 ** (bits - 1)) - 1
    max_abs = torch.max(torch.abs(w)).item()
    scale = max_abs / max(1, qmax) if max_abs > 1e-12 else 1.0
    q = torch.clamp(torch.round(w / scale), qmin, qmax).to(torch.int8)
    w_dequant = q.float() * scale
    return w_dequant, q, scale


def pack_subbyte_weights(q_int8: np.ndarray, bits: int) -> np.ndarray:
    """Pack signed 2-bit or 4-bit integer weights into contiguous uint8 bytes."""
    flat = q_int8.flatten().astype(np.int16)
    if bits == 8:
        return flat.astype(np.int8).view(np.uint8)
    if bits == 4:
        # Offset-binary map [-8, 7] -> [0, 15]
        u = (flat + 8).astype(np.uint8) & 0x0F
        if len(u) % 2 != 0:
            u = np.append(u, np.uint8(0))
        return ((u[0::2] << 4) | u[1::2]).astype(np.uint8)
    if bits == 2:
        # Offset-binary map [-2, 1] -> [0, 3]
        u = (flat + 2).astype(np.uint8) & 0x03
        pad = (-len(u)) % 4
        if pad:
            u = np.pad(u, (0, pad), constant_values=0)
        return (
            (u[0::4] << 6) | (u[1::4] << 4) | (u[2::4] << 2) | u[3::4]
        ).astype(np.uint8)
    raise ValueError(f"Unsupported bit-width: {bits}")


def unpack_subbyte_weights(packed: np.ndarray, bits: int, num_elements: int) -> np.ndarray:
    """Unpack uint8 bytes back into signed int8 weights (verifies bit-exact round-trip)."""
    if bits == 8:
        return packed.view(np.int8)[:num_elements]
    if bits == 4:
        hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
        lo = (packed & 0x0F).astype(np.int8) - 8
        out = np.empty(len(packed) * 2, dtype=np.int8)
        out[0::2] = hi
        out[1::2] = lo
        return out[:num_elements]
    if bits == 2:
        w0 = ((packed >> 6) & 0x03).astype(np.int8) - 2
        w1 = ((packed >> 4) & 0x03).astype(np.int8) - 2
        w2 = ((packed >> 2) & 0x03).astype(np.int8) - 2
        w3 = (packed & 0x03).astype(np.int8) - 2
        out = np.empty(len(packed) * 4, dtype=np.int8)
        out[0::4], out[1::4], out[2::4], out[3::4] = w0, w1, w2, w3
        return out[:num_elements]
    raise ValueError(f"Unsupported bit-width: {bits}")


@torch.no_grad()
def eval_model(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
    return 100.0 * correct / max(1, total)


def main():
    parser = argparse.ArgumentParser(description="Apply HAWQ Mixed-Precision Quantization & Bit-Packing")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sensitivity_json", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/quantized"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sensitivity = json.loads(args.sensitivity_json.read_text(encoding="utf-8"))

    npz = np.load(args.data_dir / "mitbih_processed.npz")
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(npz["X_test"]).float().unsqueeze(1),
            torch.from_numpy(npz["y_test"]).long(),
        ),
        batch_size=64,
        shuffle=False,
    )

    model = ECG1DCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    fp32_acc = eval_model(model, test_loader, device)

    packed_store: Dict[str, np.ndarray] = {}
    meta_store: Dict[str, Dict] = {}
    total_fp32_bytes = 0
    total_packed_bytes = 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in sensitivity:
                continue
            bits = int(sensitivity[name]["assigned_bits"])
            w_dequant, q_int8, scale = symmetric_quantize_tensor(param.data, bits)
            param.data.copy_(w_dequant)

            packed = pack_subbyte_weights(q_int8.cpu().numpy(), bits)
            # Verify lossless bit-pack/unpack round-trip
            unpacked = unpack_subbyte_weights(packed, bits, param.numel())
            assert np.array_equal(unpacked, q_int8.cpu().numpy().flatten()), f"Bit-pack mismatch in {name}"

            fp32_bytes = param.numel() * 4
            packed_bytes = packed.nbytes
            total_fp32_bytes += fp32_bytes
            total_packed_bytes += packed_bytes

            packed_store[name.replace(".", "_")] = packed
            meta_store[name] = {
                "bits": bits,
                "scale": scale,
                "shape": list(param.shape),
                "fp32_kb": round(fp32_bytes / 1024.0, 2),
                "packed_kb": round(packed_bytes / 1024.0, 2),
            }

    hawq_acc = eval_model(model, test_loader, device)
    reduction_pct = 100.0 * (1.0 - total_packed_bytes / max(1, total_fp32_bytes))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "hawq_sim_model.pt")
    np.savez_compressed(args.out_dir / "hawq_packed_weights.npz", **packed_store)
    (args.out_dir / "quantization_summary.json").write_text(
        json.dumps(
            {
                "fp32_accuracy_pct": round(fp32_acc, 2),
                "hawq_accuracy_pct": round(hawq_acc, 2),
                "fp32_weight_kb": round(total_fp32_bytes / 1024.0, 2),
                "hawq_packed_weight_kb": round(total_packed_bytes / 1024.0, 2),
                "theoretical_reduction_pct": round(reduction_pct, 2),
                "layers": meta_store,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"FP32 Accuracy: {fp32_acc:.2f}% -> HAWQ Mixed-Precision Accuracy: {hawq_acc:.2f}%")
    print(
        f"Weight Footprint: {total_fp32_bytes/1024:.2f} KB -> {total_packed_bytes/1024:.2f} KB "
        f"({reduction_pct:.1f}% theoretical reduction)"
    )


if __name__ == "__main__":
    main()
