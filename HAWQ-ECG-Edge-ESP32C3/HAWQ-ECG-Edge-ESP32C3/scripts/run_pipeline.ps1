# End-to-End HAWQ-ECG Pipeline (Windows PowerShell)
param(
    [string]$ModeFlag = "--download"
)

$ErrorActionPreference = "Stop"

python src/data_preprocessing.py --raw_dir data/raw/mitdb --out_dir data/processed $ModeFlag
python src/train.py --data_dir data/processed --out_dir outputs/checkpoints --epochs 25
python src/hawq_profiler.py `
    --checkpoint outputs/checkpoints/best_fp32.pt `
    --data_dir data/processed `
    --num_hutchinson_samples 50 `
    --out_json outputs/hawq_sensitivity.json
python src/quantize.py `
    --checkpoint outputs/checkpoints/best_fp32.pt `
    --sensitivity_json outputs/hawq_sensitivity.json `
    --data_dir data/processed `
    --out_dir outputs/quantized
python src/evaluate.py `
    --checkpoint outputs/quantized/hawq_sim_model.pt `
    --data_dir data/processed `
    --sensitivity_json outputs/hawq_sensitivity.json `
    --out_dir outputs/figures

Write-Host "Pipeline complete. Run src/export_tflite.py next to generate firmware/xiao_esp32c3_ecg/include/model_data.h."
