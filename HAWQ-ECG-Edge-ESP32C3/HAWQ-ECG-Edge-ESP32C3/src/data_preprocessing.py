"""
MIT-BIH Arrhythmia Dataset Preprocessing & R-Peak Segmentation.

Implements Section III.B of the paper:
- 1st-order Butterworth bandpass filter (0.5 - 50.0 Hz) at 360 Hz sampling rate
- 300-sample heartbeat window anchored on the R-peak (~0.83 seconds)
- Mapping to the 5 standard AAMI classes: N, S, V, F, Q
- Stratified 80/20 beat-level split (11,680 train / 2,920 test) or optional
  patient-independent De Chazal split.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split

# Standard MIT-BIH -> AAMI EC57 symbol mapping
AAMI_MAP: Dict[str, int] = {
    # Class 0: N (Normal)
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    # Class 1: S (Supraventricular ectopic)
    "A": 1, "a": 1, "J": 1, "S": 1,
    # Class 2: V (Ventricular ectopic)
    "V": 2, "E": 2,
    # Class 3: F (Fusion)
    "F": 3,
    # Class 4: Q (Unknown / Paced / Unclassifiable)
    "/": 4, "f": 4, "Q": 4,
}

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

# Paper Table I balanced subset targets (14,600 total beats)
PAPER_CLASS_COUNTS = {0: 9320, 1: 2500, 2: 1840, 3: 615, 4: 325}

# De Chazal patient-independent DS1 / DS2 record splits (excluding paced 102, 104, 107, 217)
DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
]
DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
]
ALL_RECORDS = sorted(DS1_RECORDS + DS2_RECORDS + ["102", "104", "107", "217"])


def butterworth_bandpass(
    signal: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 50.0,
    fs: float = 360.0,
    order: int = 1,
) -> np.ndarray:
    """Apply a first-order Butterworth bandpass filter (0.5-50.0 Hz)."""
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signal).astype(np.float32)


def extract_record_beats(
    record_path: Path,
    window_size: int = 300,
    fs: float = 360.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a single MIT-BIH record via wfdb, filter it, and segment 300-sample beats."""
    import wfdb

    record = wfdb.rdrecord(str(record_path))
    annotation = wfdb.rdann(str(record_path), "atr")

    # Prefer MLII lead when available; fall back to channel 0
    lead_idx = record.sig_name.index("MLII") if "MLII" in record.sig_name else 0
    raw_sig = record.p_signal[:, lead_idx]

    if np.isnan(raw_sig).any():
        raw_sig = np.nan_to_num(raw_sig, nan=0.0)

    filtered = butterworth_bandpass(raw_sig, 0.5, 50.0, fs=fs, order=1)

    half_win = window_size // 2
    beats: List[np.ndarray] = []
    labels: List[int] = []

    for r_peak, sym in zip(annotation.sample, annotation.symbol):
        if sym not in AAMI_MAP:
            continue
        start = r_peak - half_win
        end = r_peak + half_win
        if start < 0 or end > len(filtered):
            continue
        segment = filtered[start:end]
        if len(segment) != window_size or np.std(segment) < 1e-6:
            continue
        # Per-beat z-score normalization
        segment = (segment - np.mean(segment)) / (np.std(segment) + 1e-8)
        beats.append(segment)
        labels.append(AAMI_MAP[sym])

    if not beats:
        return np.empty((0, window_size), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.asarray(beats, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def subsample_to_paper_distribution(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Isolate the 14,600-beat subset matching Table I class distribution."""
    rng = np.random.default_rng(seed)
    selected_idx = []
    for cls_id, target_count in PAPER_CLASS_COUNTS.items():
        cls_indices = np.where(y == cls_id)[0]
        if len(cls_indices) == 0:
            continue
        n_take = min(len(cls_indices), target_count)
        chosen = rng.choice(cls_indices, size=n_take, replace=False)
        selected_idx.append(chosen)

    all_idx = np.concatenate(selected_idx)
    rng.shuffle(all_idx)
    return X[all_idx], y[all_idx]


def generate_synthetic_dataset(
    out_dir: Path,
    window_size: int = 300,
    seed: int = 42,
) -> None:
    """Generate a synthetic 5-class ECG-like dataset for offline CI/smoke testing."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 0.833, window_size, dtype=np.float32)

    X_list, y_list = [], []
    # Distinct synthetic P-QRS-T morphological templates per AAMI class
    templates = {
        0: (0.15, 0.30, 1.0, 0.50, 0.30, 0.72, 0.020),  # Normal
        1: (0.05, 0.25, 0.85, 0.44, 0.25, 0.68, 0.018), # Supraventricular
        2: (0.00, 0.28, -1.1, 0.52, -0.35, 0.74, 0.045),# Ventricular (wide QRS)
        3: (0.10, 0.30, 0.65, 0.50, -0.20, 0.70, 0.032),# Fusion
        4: (0.12, 0.32, 0.90, 0.48, 0.40, 0.75, 0.038), # Unknown
    }

    for cls_id, count in PAPER_CLASS_COUNTS.items():
        # Use 10% scale in synthetic mode for fast smoke testing if desired
        p_a, p_c, r_a, r_c, t_a, t_c, qrs_w = templates[cls_id]
        n_samples = max(50, count // 10)
        for _ in range(n_samples):
            jitter = rng.normal(0.0, 0.01)
            sig = (
                p_a * np.exp(-0.5 * ((t - (p_c + jitter)) / 0.03) ** 2)
                + r_a * np.exp(-0.5 * ((t - (r_c + jitter)) / qrs_w) ** 2)
                + t_a * np.exp(-0.5 * ((t - (t_c + jitter)) / 0.05) ** 2)
                + rng.normal(0.0, 0.05, size=window_size)
            ).astype(np.float32)
            sig = (sig - sig.mean()) / (sig.std() + 1e-8)
            X_list.append(sig)
            y_list.append(cls_id)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "mitbih_processed.npz",
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
    )
    print(f"[Synthetic Mode] Saved {len(X_train)} train / {len(X_test)} test beats to {out_dir / 'mitbih_processed.npz'}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess MIT-BIH Arrhythmia Database")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw/mitdb"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split_mode", choices=["beat", "patient"], default="beat")
    parser.add_argument("--download", action="store_true", help="Download MIT-BIH from PhysioNet via wfdb")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic data for offline testing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic_dataset(args.out_dir, seed=args.seed)
        return

    import wfdb

    if args.download:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MIT-BIH Arrhythmia Database to {args.raw_dir} ...")
        wfdb.dl_database("mitdb", dl_dir=str(args.raw_dir))

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.split_mode == "patient":
        X_tr, y_tr, X_te, y_te = [], [], [], []
        for rec in DS1_RECORDS:
            bx, by = extract_record_beats(args.raw_dir / rec)
            if len(bx):
                X_tr.append(bx)
                y_tr.append(by)
        for rec in DS2_RECORDS:
            bx, by = extract_record_beats(args.raw_dir / rec)
            if len(bx):
                X_te.append(bx)
                y_te.append(by)
        X_train, y_train = np.concatenate(X_tr), np.concatenate(y_tr)
        X_test, y_test = np.concatenate(X_te), np.concatenate(y_te)
    else:
        X_all, y_all = [], []
        for rec in ALL_RECORDS:
            rec_file = args.raw_dir / rec
            if not rec_file.with_suffix(".hea").exists():
                continue
            bx, by = extract_record_beats(rec_file)
            if len(bx):
                X_all.append(bx)
                y_all.append(by)
        if not X_all:
            raise FileNotFoundError(
                f"No MIT-BIH records found in {args.raw_dir}. Pass --download or --synthetic."
            )
        X = np.concatenate(X_all)
        y = np.concatenate(y_all)
        X, y = subsample_to_paper_distribution(X, y, seed=args.seed)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=args.seed, stratify=y
        )

    out_path = args.out_dir / "mitbih_processed.npz"
    np.savez_compressed(
        out_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    print(f"Saved processed dataset to {out_path}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  Class {name}: train={(y_train == idx).sum()}, test={(y_test == idx).sum()}")


if __name__ == "__main__":
    main()
