# Hardware Deployment Guide — Seeed Studio XIAO ESP32-C3

## Target Board Specifications

| Specification | Value |
| :--- | :--- |
| **Board** | Seeed Studio XIAO ESP32-C3 |
| **Processor** | 32-bit RISC-V single-core @ up to 160 MHz |
| **SRAM** | 400 KB (89.13 KB used by static Tensor Arena) |
| **Flash** | 4 MB (771.39 KB total compiled firmware) |
| **Connectivity** | Wi-Fi 802.11 b/g/n + Bluetooth 5.0 BLE (external RF antenna) |
| **Form Factor** | 21 × 17.5 mm, USB-C power & flashing |
| **Active Inference Power** | 66.00 mW (`8.25 mJ` per 125 ms heartbeat classification) |

## Optional AD8232 Single-Lead ECG Sensor Wiring

For live human ECG testing (future wearable integration described in Section VI), wire an **AD8232** analog front-end as follows and set `USE_LIVE_AD8232 = true` in `firmware/xiao_esp32c3_ecg/src/main.cpp`:

| AD8232 Pin | XIAO ESP32-C3 Pin | GPIO | Function |
| :--- | :--- | :--- | :--- |
| `3.3V` | `3V3` | — | 3.3 V regulated power |
| `GND` | `GND` | — | Common ground |
| `OUTPUT` | `A0` / `D0` | `GPIO2` | Analog ECG signal (12-bit ADC @ 360 Hz) |
| `LO+` | `D1` | `GPIO3` | Leads-Off Detection (+) |
| `LO-` | `D2` | `GPIO4` | Leads-Off Detection (-) |

## Build & Flash with PlatformIO

### Linux / macOS
```bash
cd firmware/xiao_esp32c3_ecg
pio run
pio run --target upload
pio device monitor --baud 115200
```

### Windows PowerShell
```powershell
cd firmware\xiao_esp32c3_ecg
pio run
pio run --target upload --upload-port COM5
pio device monitor --port COM5 --baud 115200
```

*(Replace `COM5` with the active COM port shown in Device Manager when the XIAO ESP32-C3 is connected via USB-C.)*

## Uploading Directly to GitHub

After unzipping `HAWQ-ECG-Edge-ESP32C3.zip`, push directly to a new GitHub repository:

```bash
cd HAWQ-ECG-Edge-ESP32C3
git init
git add .
git commit -m "Initial commit: HAWQ-ECG ultra-low-power edge classification framework"
git branch -M main
git remote add origin https://github.com/<your-username>/HAWQ-ECG-Edge-ESP32C3.git
git push -u origin main
```
