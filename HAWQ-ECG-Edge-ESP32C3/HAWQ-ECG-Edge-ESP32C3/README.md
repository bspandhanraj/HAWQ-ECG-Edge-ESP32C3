# Hessian-Aware Quantization Framework for Efficient Ultra-Low-Power ECG Classification on Edge Devices

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![TFLite Micro](https://img.shields.io/badge/TFLite-Micro-FF6F00.svg)](https://www.tensorflow.org/lite/microcontrollers)
[![Target MCU](https://img.shields.io/badge/MCU-Seeed%20XIAO%20ESP32--C3-00979D.svg)](https://wiki.seeedstudio.com/XIAO_ESP32C3_Getting_Started/)

Official implementation and bare-metal firmware repository for:

> **Hessian-Aware Quantization Framework for Efficient Ultra-Low-Power ECG Classification on Edge Devices**  
> Spandhan Raj Bondaladinne, Praveena Segu, and Subhashini D  
> Department of Electronics and Communication Engineering (ECE), Mahatma Gandhi Institute of Technology (MGIT), Hyderabad, India

---

## Overview

Real-time arrhythmia classification on wearable biomedical devices is constrained by strict flash, SRAM, latency, and power budgets. Standard uniform quantization degrades clinical diagnostic accuracy, while unquantized 32-bit floating-point (FP32) 1D-CNNs exceed microcontroller SRAM limits.

This framework implements an end-to-end **Hessian-Aware Automated Quantization (HAWQ)** pipeline for 1D-CNN ECG arrhythmia classification deployed on a **Seeed Studio XIAO ESP32-C3** (32-bit RISC-V @ 160 MHz, 400 KB SRAM, 4 MB Flash):

1. **MIT-BIH Preprocessing & Segmentation**: 1st-order Butterworth bandpass filtering (`0.5–50.0 Hz`), 300-sample R-peak anchored windows (`~0.83 s` at `360 Hz`), mapped to the 5 standard AAMI classes (`N`, `S`, `V`, `F`, `Q`).
2. **Baseline 1D-CNN Training**: 3-block 1D-CNN (`16 → 32 → 64` filters, kernels `7, 5, 3`) trained in PyTorch (`99.14%` FP32 validation accuracy).
3. **Second-Order Sensitivity Profiling (HAWQ)**: Hutchinson's randomized trace estimator with Rademacher vectors and Hessian-Vector Products (HVPs) to compute normalized layer-wise sensitivity $\bar{\Omega}_i$.
4. **Mixed-Precision Quantization & Sub-Byte Bit-Packing**: Sensitive convolutional layers remain at **8-bit**, while robust parameter-heavy dense layers are compressed to **4-bit** and **2-bit**, packed into byte-addressable INT8 containers.
5. **Cross-Framework Edge Deployment**: `PyTorch → ONNX → TensorFlow → TFLite INT8 (.tflite) → C++ Hex Array (model_data.h) → TFLM on ESP32-C3`.

---

## Key Results

### Model & Hardware Performance (Seeed Studio XIAO ESP32-C3)

| Precision Strategy | Diagnostic Accuracy | Standalone Model Size | Runtime SRAM | Inference Latency | Active Power |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Unquantized)** | 99.14% | 1.25 MB | OOM (Crash) | OOM (Est. 450–500 ms) | 5–15 W |
| **Uniform INT8 (PTQ)** | 98.21% | 317.53 KB | ~112.40 KB | 148.00 ms | — |
| **HAWQ (Mixed-Precision)** | **98.85%** | **317.53 KB** (83.50 KB theoretical packed) | **89.13 KB** | **125.00 ms** | **66.00 mW** (8.25 mJ/inf) |

- **Flash Footprint**: Standalone `.tflite` compressed by **74.6%** (`1.25 MB → 317.53 KB`); theoretical packed weights reduced by **93.3%** (`83.50 KB`); complete flashed firmware (model + TFLM + FreeRTOS + drivers) is **771.39 KB**.
- **SRAM Reduction**: **73.3%** reduction (`89.13 KB` static Tensor Arena).
- **Power Reduction**: **75.6%** active power reduction (`66.00 mW`, `8.25 mJ` per clinical inference).

### Layer-Wise Hessian Sensitivity & Bit Allocation

| Network Layer | Parameter Count | Normalized Hessian Trace ($\bar{\Omega}_i$) | Assigned Precision | FP32 Size | HAWQ Packed Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `features.0.weight` (Conv1) | 320 | 0.088408 | **8-bit** | 1.28 KB | 0.32 KB |
| `features.4.weight` (Conv2) | 4,096 | 0.000687 | **8-bit** | 16.38 KB | 4.10 KB |
| `features.8.weight` (Conv3) | 8,192 | 0.000657 | **4-bit** | 32.77 KB | 4.10 KB |
| `classifier.4.weight` (Dense2) | 200 | 0.000035 | **4-bit** | 0.80 KB | 0.10 KB |
| `classifier.0.weight` (Dense1) | 299,520 | 0.000007 | **2-bit** | 1,198.08 KB | 74.88 KB |
| **Total** | **312,328** | — | **Mixed** | **1,249.31 KB** | **83.50 KB** |

### Class-Wise Clinical Performance (2,920 Test Beats)

| AAMI Class | Extracted Beats | Train (80%) | Test (20%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **N** (Normal) | 9,320 | 7,456 | 1,864 | 98.87 | 98.98 | 98.93 |
| **S** (Supraventricular) | 2,500 | 2,000 | 500 | 97.19 | 97.00 | 97.10 |
| **V** (Ventricular) | 1,840 | 1,472 | 368 | 96.99 | 96.47 | 96.73 |
| **F** (Fusion) | 615 | 492 | 123 | 94.40 | 95.93 | 95.16 |
| **Q** (Unknown) | 325 | 260 | 65 | 96.88 | 95.38 | 96.12 |
| **Total / Macro Avg** | **14,600** | **11,680** | **2,920** | **96.87** | **96.75** | **96.81** |

---

## Repository Structure

```text
HAWQ-ECG-Edge-ESP32C3/
├── configs/
│   └── config.yaml                  # Filter, training, HAWQ bit-width, and export settings
├── docs/
│   └── HARDWARE_SETUP.md            # XIAO ESP32-C3 pinout, AD8232 wiring, PlatformIO/Arduino flashing guide
├── firmware/
│   └── xiao_esp32c3_ecg/
│       ├── platformio.ini           # PlatformIO environment for Seeed Studio XIAO ESP32-C3
│       ├── include/
│       │   ├── bit_unpack.h         # Inline C++ 2-bit & 4-bit INT8 sub-byte unpacking helpers
│       │   └── model_data.h         # TFLite FlatBuffer C++ hex array (generated by export_tflite.py)
│       └── src/
│           └── main.cpp             # Bare-metal TFLM inference engine with static 89.13 KB Tensor Arena
├── paper/
│   └── Hessian_Aware_Quantization_Framework_for_Efficient_Ultra_Low_Power_ECG_Classification_on_Edge_Devices.pdf
├── scripts/
│   ├── run_pipeline.sh              # End-to-end Linux/macOS pipeline script
│   └── run_pipeline.ps1             # End-to-end Windows PowerShell pipeline script
├── src/
│   ├── data_preprocessing.py        # MIT-BIH PhysioNet loader, Butterworth filter, R-peak windowing
│   ├── model.py                     # Baseline 1D-CNN PyTorch architecture
│   ├── train.py                     # FP32 training loop (Adam, Cross-Entropy, 25 epochs)
│   ├── hawq_profiler.py             # Hutchinson's HVP trace estimator & bit-width allocator
│   ├── quantize.py                  # Symmetric mixed-precision quantization & sub-byte bit-packing
│   ├── export_tflite.py             # PyTorch -> ONNX -> TF -> TFLite INT8 -> C++ header exporter
│   └── evaluate.py                  # Clinical metrics, confusion matrix, and sensitivity plots
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/<your-username>/HAWQ-ECG-Edge-ESP32C3.git
cd HAWQ-ECG-Edge-ESP32C3

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Dataset Preparation (MIT-BIH Arrhythmia Database)

Download the MIT-BIH Arrhythmia Database from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) into `data/raw/mitdb/` (or allow `wfdb` to download it automatically):

```bash
python src/data_preprocessing.py --raw_dir data/raw/mitdb --out_dir data/processed --download
```

*(For a quick offline dry-run without downloading PhysioNet records, pass `--synthetic` to generate synthetic 300-sample 5-class ECG waveforms.)*

### 3. Train Baseline FP32 1D-CNN

```bash
python src/train.py --data_dir data/processed --out_dir outputs/checkpoints --epochs 25
```

### 4. Compute Second-Order Hessian Sensitivity (HAWQ)

```bash
python src/hawq_profiler.py     --checkpoint outputs/checkpoints/best_fp32.pt     --data_dir data/processed     --num_hutchinson_samples 50     --out_json outputs/hawq_sensitivity.json
```

### 5. Apply Mixed-Precision Quantization & Sub-Byte Bit-Packing

```bash
python src/quantize.py     --checkpoint outputs/checkpoints/best_fp32.pt     --sensitivity_json outputs/hawq_sensitivity.json     --data_dir data/processed     --out_dir outputs/quantized
```

### 6. Export to TFLite INT8 & C++ Header for ESP32-C3

```bash
python src/export_tflite.py     --checkpoint outputs/quantized/hawq_sim_model.pt     --data_dir data/processed     --out_tflite outputs/export/ecg_hawq_int8.tflite     --out_header firmware/xiao_esp32c3_ecg/include/model_data.h
```

### 7. Evaluate & Generate Paper Figures

```bash
python src/evaluate.py     --checkpoint outputs/quantized/hawq_sim_model.pt     --data_dir data/processed     --sensitivity_json outputs/hawq_sensitivity.json     --out_dir outputs/figures
```

### 8. Flash Firmware to Seeed Studio XIAO ESP32-C3

See [`docs/HARDWARE_SETUP.md`](docs/HARDWARE_SETUP.md) for complete wiring tables (including optional AD8232 ECG front-end) and PlatformIO / Arduino IDE build instructions:

```bash
cd firmware/xiao_esp32c3_ecg
pio run --target upload
pio device monitor --baud 115200
```

---

## Note on Clinical Generalization

As noted in Section III.B of the paper, the benchmark uses a stratified 80/20 beat-level split (`11,680` train / `2,920` test) to maintain balanced AAMI classes while profiling ESP32-C3 memory, latency, and power boundaries. For clinical deployment across unseen patients, enable patient-independent splitting (e.g., De Chazal protocol) in `src/data_preprocessing.py --split_mode patient`.

---

## Citation

If you use this code or paper in your research, please cite:

```bibtex
@inproceedings{bondaladinne2026hawq_ecg,
  title     = {Hessian-Aware Quantization Framework for Efficient Ultra-Low-Power ECG Classification on Edge Devices},
  author    = {Bondaladinne, Spandhan Raj and Segu, Praveena and D, Subhashini},
  institution = {Mahatma Gandhi Institute of Technology (MGIT), Hyderabad, India},
  year      = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
