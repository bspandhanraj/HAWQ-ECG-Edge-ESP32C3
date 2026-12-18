/**
 * Placeholder TFLite FlatBuffer C++ Header.
 *
 * Run `python src/export_tflite.py` to overwrite this file with the trained,
 * HAWQ-quantized INT8 `.tflite` FlatBuffer (~317.53 KB) for your Seeed Studio XIAO ESP32-C3.
 */

#ifndef ECG_HAWQ_MODEL_DATA_H_
#define ECG_HAWQ_MODEL_DATA_H_

#include <cstdint>

alignas(16) const unsigned char g_ecg_hawq_model_data[] = {
    0x00, 0x00, 0x00, 0x00
};
const unsigned int g_ecg_hawq_model_data_len = 4;

#endif  // ECG_HAWQ_MODEL_DATA_H_
