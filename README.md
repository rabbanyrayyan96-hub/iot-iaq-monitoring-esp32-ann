# IoT Indoor Air Quality Monitor with On-Device ANN (ESP32)

Real-time Indoor Air Quality (IAQ) and thermal-comfort monitoring for a laboratory room. An **ESP32** reads a DHT22 and an MQ-135, classifies the room into four levels with a small **neural network running on the microcontroller (TensorFlow Lite)**, drives an LED + buzzer early-warning output, and serves a live dashboard from its own Wi-Fi access point.

> Embedded Systems & IoT final project, S1 Robotics and Artificial Intelligence, Universitas Airlangga (2026). Team project (group of 4).

## What it does

| Status | Class | LED | Buzzer |
|---|---|---|---|
| 0 | Aman (Safe) | solid | off |
| 1 | Normal | slow blink | off |
| 2 | Waspada (Alert) | fast blink | intermittent beep |
| 3 | Bahaya (Danger) | strobe | continuous |

- Sensing: **DHT22** (temperature, humidity) and **MQ-135** (gas / CO2 estimate)
- Edge AI: ANN inference on the ESP32 every 3 s, inputs standardised with the same mean/std used in training (`model_config.h`)
- Connectivity: ESP32 runs as a Wi-Fi access point and hosts a web dashboard (`/`) plus a JSON endpoint (`/data`) readable from a phone
- Power: 2x 18650 in series, LM2596 buck converter to 5 V

## Architecture

Three-layer IoT design: perception (sensors), network (ESP32 access point + web server), presentation (browser dashboard).

| Pin | Function |
|---|---|
| GPIO22 | DHT22 data |
| GPIO34 | MQ-135 analog out (ADC) |
| GPIO18 | Indicator LED (220 ohm series resistor) |
| GPIO19 | Active buzzer |

## Model

- Dataset: 1,845 samples, inputs Humidity, Temperature, TVOC, CO2, label = status 0-3
- Split 80:20 (1,476 train / 369 test), `random_state=42`
- Preprocessing: StandardScaler (z-score), constants exported to the firmware
- Network: Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(4, Softmax), converted to `.tflite`
- **Test accuracy 92.1%** (train 91.9%, no significant overfitting)

Confusion matrix on the test set (rows = actual, columns = predicted):

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0 Aman** | 128 | 8 | 0 | 0 |
| **1 Normal** | 5 | 89 | 3 | 4 |
| **2 Waspada** | 0 | 2 | 30 | 0 |
| **3 Bahaya** | 0 | 7 | 0 | 93 |

## Repository layout

```
firmware/iaq_predictive/   ESP32 sketch (.ino) + model_data.h + model_config.h
model/model.tflite         Trained TensorFlow Lite model
data/                      Training dataset (CSV, no header row)
docs/                      Full project report (PDF, Indonesian)
```

## Build and run

1. Install the Arduino IDE (or PlatformIO) with the **ESP32** board package.
2. Install libraries: `Chirale_TensorFlowLite`, `ArduTFLite`, `DHT sensor library`, `MQ135`.
3. Open `firmware/iaq_predictive/iaq_predictive.ino`, select *ESP32 Dev Module*, upload.
4. Join the Wi-Fi network `IAQ_Predictive_Grup7` and open the IP printed on the Serial Monitor (typically `192.168.4.1`).

## Notes

- The model training notebook is not part of this repository; the exported model, scaler constants and dataset are.
- The access-point password in the sketch is a throwaway lab credential; change it if you deploy this anywhere real.

## Team

Aulia Rizky Arief Wicaksono, Kesya Alifa Ananta, Natasya Wulansari, Rayyan Rabbani Basith

## My contribution

> TODO (Rayyan): write 2-3 bullets, e.g. which part you built (firmware, model training, circuit, dashboard, report).
