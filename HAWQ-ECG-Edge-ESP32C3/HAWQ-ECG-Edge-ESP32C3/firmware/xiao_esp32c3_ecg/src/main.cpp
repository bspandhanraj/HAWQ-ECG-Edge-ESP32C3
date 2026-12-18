/**
 * Bare-Metal ECG Arrhythmia Classification Firmware for Seeed Studio XIAO ESP32-C3.
 *
 * Hardware Profile (Section IV.A & V.C):
 *   - MCU: 32-bit RISC-V single-core @ 160 MHz (400 KB SRAM, 4 MB Flash)
 *   - Static Tensor Arena: 89.13 KB (91,270 bytes) pre-allocated in SRAM
 *   - Input: 300-sample R-peak anchored ECG window (~0.83 s @ 360 Hz)
 *   - Output: 5 AAMI Arrhythmia Classes (N, S, V, F, Q)
 *   - Measured Performance: 125 ms latency, 66.00 mW active power (8.25 mJ/inference)
 */

#include <Arduino.h>
#include <cmath>
#include <cstdint>

#include "TensorFlowLite_ESP32.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "bit_unpack.h"
#include "model_data.h"

// Optional AD8232 analog ECG front-end pins on Seeed Studio XIAO ESP32-C3
constexpr int PIN_ECG_ADC = A0;     // GPIO2 (ADC1_CH2)
constexpr int PIN_LO_PLUS = D1;     // GPIO3 (Leads-Off +)
constexpr int PIN_LO_MINUS = D2;    // GPIO4 (Leads-Off -)
constexpr bool USE_LIVE_AD8232 = false;

constexpr int ECG_WINDOW_LEN = 300;
constexpr int NUM_AAMI_CLASSES = 5;
constexpr size_t kTensorArenaSize = 91270;  // 89.13 KB static SRAM arena

static const char* kAamiLabels[NUM_AAMI_CLASSES] = {
    "N (Normal)",
    "S (Supraventricular)",
    "V (Ventricular)",
    "F (Fusion)",
    "Q (Unknown)",
};

alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

static tflite::MicroErrorReporter micro_error_reporter;
static tflite::AllOpsResolver resolver;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

// Collect 300-sample ECG beat window (either from AD8232 ADC @ 360 Hz or synthetic SIL test beat)
static void acquire_ecg_window(float out_window[ECG_WINDOW_LEN]) {
    if (USE_LIVE_AD8232) {
        const unsigned long sample_period_us = 2778;  // 1 / 360 Hz
        for (int i = 0; i < ECG_WINDOW_LEN; ++i) {
            unsigned long t0 = micros();
            out_window[i] = static_cast<float>(analogRead(PIN_ECG_ADC));
            while (micros() - t0 < sample_period_us) {
                // Busy-wait for uniform 360 Hz sampling
            }
        }
    } else {
        // Software-in-the-loop synthetic Normal beat template for bench verification
        for (int i = 0; i < ECG_WINDOW_LEN; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(ECG_WINDOW_LEN);
            float p_wave = 0.15f * expf(-0.5f * powf((t - 0.30f) / 0.03f, 2.0f));
            float qrs    = 1.00f * expf(-0.5f * powf((t - 0.50f) / 0.02f, 2.0f));
            float t_wave = 0.30f * expf(-0.5f * powf((t - 0.72f) / 0.05f, 2.0f));
            out_window[i] = p_wave + qrs + t_wave;
        }
    }

    // Z-score normalize window
    float mean = 0.0f;
    for (int i = 0; i < ECG_WINDOW_LEN; ++i) mean += out_window[i];
    mean /= ECG_WINDOW_LEN;

    float var = 0.0f;
    for (int i = 0; i < ECG_WINDOW_LEN; ++i) {
        float d = out_window[i] - mean;
        var += d * d;
    }
    float std_dev = sqrtf(var / ECG_WINDOW_LEN) + 1e-6f;
    for (int i = 0; i < ECG_WINDOW_LEN; ++i) {
        out_window[i] = (out_window[i] - mean) / std_dev;
    }
}

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("\n=== HAWQ-ECG Edge Classifier (Seeed Studio XIAO ESP32-C3) ===");

    if (USE_LIVE_AD8232) {
        pinMode(PIN_LO_PLUS, INPUT);
        pinMode(PIN_LO_MINUS, INPUT);
        analogReadResolution(12);
    }

    if (g_ecg_hawq_model_data_len <= 4) {
        Serial.println("[ERROR] Placeholder model_data.h detected.");
        Serial.println("Run `python src/export_tflite.py` to generate the INT8 FlatBuffer header.");
        while (true) {
            delay(1000);
        }
    }

    const tflite::Model* model = tflite::GetModel(g_ecg_hawq_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("[ERROR] TFLite schema version mismatch.");
        while (true) {
            delay(1000);
        }
    }

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize, &micro_error_reporter
    );
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("[ERROR] AllocateTensors() failed. Check kTensorArenaSize.");
        while (true) {
            delay(1000);
        }
    }

    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);

    Serial.printf("Model loaded successfully. Arena used: %u / %u bytes\n",
                  static_cast<unsigned>(interpreter->arena_used_bytes()),
                  static_cast<unsigned>(kTensorArenaSize));
}

void loop() {
    if (USE_LIVE_AD8232 && (digitalRead(PIN_LO_PLUS) == HIGH || digitalRead(PIN_LO_MINUS) == HIGH)) {
        Serial.println("[WARN] AD8232 leads-off detected.");
        delay(500);
        return;
    }

    static float ecg_window[ECG_WINDOW_LEN];
    acquire_ecg_window(ecg_window);

    // Quantize float ECG window into INT8 input tensor
    const float in_scale = input_tensor->params.scale;
    const int32_t in_zero = input_tensor->params.zero_point;
    for (int i = 0; i < ECG_WINDOW_LEN; ++i) {
        int32_t q = static_cast<int32_t>(roundf(ecg_window[i] / in_scale)) + in_zero;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        input_tensor->data.int8[i] = static_cast<int8_t>(q);
    }

    unsigned long t_start = millis();
    TfLiteStatus status = interpreter->Invoke();
    unsigned long latency_ms = millis() - t_start;

    if (status != kTfLiteOk) {
        Serial.println("[ERROR] Inference failed.");
        delay(1000);
        return;
    }

    // Dequantize INT8 output logits and pick top AAMI class
    const float out_scale = output_tensor->params.scale;
    const int32_t out_zero = output_tensor->params.zero_point;
    int best_class = 0;
    float best_score = -1e9f;

    for (int c = 0; c < NUM_AAMI_CLASSES; ++c) {
        float score = (output_tensor->data.int8[c] - out_zero) * out_scale;
        if (score > best_score) {
            best_score = score;
            best_class = c;
        }
    }

    Serial.printf("Prediction: %-22s | Latency: %lu ms | Score: %.3f\n",
                  kAamiLabels[best_class], latency_ms, best_score);
    delay(1000);
}
