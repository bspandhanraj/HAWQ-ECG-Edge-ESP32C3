#!/usr/bin/env bash
set -euo pipefail

# End-to-End HAWQ-ECG Training, Profiling, Quantization & Export Pipeline
# Pass --synthetic to run a fast offline smoke test without downloading MIT-BIH.

MODE_FLAG="${1:-"--download"}"

python3 src/data_preprocessing.py --raw_dir data/raw/mitdb --out_dir data/processed "${MODE_FLAG}"
python3 src/train.py --data_dir data/processed --out_dir outputs/checkpoints --epochs 25
python3 src/hawq_profiler.py     --checkpoint outputs/checkpoints/best_fp32.pt     --data_dir data/processed     --num_hutchinson_samples 50     --out_json outputs/hawq_sensitivity.json
python3 src/quantize.py     --checkpoint outputs/checkpoints/best_fp32.pt     --sensitivity_json outputs/hawq_sensitivity.json     --data_dir data/processed     --out_dir outputs/quantized
python3 src/evaluate.py     --checkpoint outputs/quantized/hawq_sim_model.pt     --data_dir data/processed     --sensitivity_json outputs/hawq_sensitivity.json     --out_dir outputs/figures

echo "Pipeline complete. To generate the ESP32-C3 C++ header, run:"
echo "  python3 src/export_tflite.py --checkpoint outputs/quantized/hawq_sim_model.pt"
