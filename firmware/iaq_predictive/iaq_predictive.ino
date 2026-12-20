#include <WiFi.h>
#include <WebServer.h>
#include <Chirale_TensorFlowLite.h>
#include <ArduTFLite.h>
#include <DHT.h>
#include <MQ135.h>
#include "model_data.h"
#include "model_config.h"

#define DHTPIN 22
#define DHTTYPE DHT22
#define MQ135_PIN 34
#define LED_PIN 18
#define BUZZER_PIN 19

#define NUM_INPUTS 4
#define NUM_OUTPUTS 4
#define TENSOR_ARENA_SIZE (8 * 1024)

#define INFERENCE_INTERVAL 3000
#define BLINK_SLOW_INTERVAL 1000
#define BLINK_FAST_INTERVAL 200
#define BLINK_STROBE_INTERVAL 60

const char* AP_SSID = "IAQ_Predictive_Grup7";
const char* AP_PASSWORD = "iaq12345";

DHT dht(DHTPIN, DHTTYPE);
MQ135 mq135Sensor(MQ135_PIN);
WebServer server(80);

alignas(16) byte tensorArena[TENSOR_ARENA_SIZE];

const char* classLabels[NUM_OUTPUTS] = { "Aman", "Normal", "Waspada", "Bahaya" };

int currentStatus = 0;
float lastHumidity = 0;
float lastTemperature = 0;
int lastMQ135Raw = 0;
float lastCO2ppm = 0;
float lastProb = 0;

unsigned long lastInferenceMillis = 0;
unsigned long lastBlinkMillis = 0;
bool ledState = false;

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Indoor Air Quality Dashboard</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
                font-family: Arial, sans-serif;
            }
            body {
                background: radial-gradient(circle at top left, #6f2a6f 0%, #33244f 35%, #0f172a 100%);
                color: white;
                display: flex;
                justify-content: center;
                min-height: 100vh;
                padding: 20px;
            }
            .container {
                width: 390px;
            }
            h1 {
                text-align: center;
                font-size: 22px;
                margin-bottom: 18px;
                font-weight: bold;
            }
            .grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 12px;
            }
            .card {
                background: #313946;
                border-radius: 18px;
                padding: 15px;
                box-shadow: 0 8px 20px rgba(0, 0, 0, .25);
            }
            .status {
                grid-column: 1 / 3;
                padding: 22px;
                text-align: center;
                border-radius: 18px;
                transition: .3s;
            }
            .statusTitle {
                font-size: 15px;
                opacity: .8;
            }
            .statusValue {
                font-size: 34px;
                font-weight: bold;
                margin-top: 8px;
            }
            .confidence {
                margin-top: 10px;
                font-size: 14px;
            }
            .Aman {
                background: #0d8f4f;
            }
            .Normal {
                background: #1b63d8;
            }
            .Waspada {
                background: #d58c0f;
            }
            .Bahaya {
                background: #d33131;
            }
            .label {
                font-size: 12px;
                color: #aeb7c3;
                text-transform: uppercase;
            }
            .value {
                font-size: 28px;
                font-weight: bold;
                margin-top: 8px;
            }
            .full {
                grid-column: 1 / 3;
            }
            .gaugeContainer {
                display: flex;
                justify-content: center;
                align-items: center;
                margin-top: 10px;
            }
            svg {
                overflow: visible;
            }
            .track {
                fill: none;
                stroke: #555;
                stroke-width: 12;
            }
            .progressTemp {
                fill: none;
                stroke: #ff6b81;
                stroke-width: 12;
                stroke-linecap: round;
                stroke-dasharray: 251;
                stroke-dashoffset: 251;
                transition: 1s;
            }
            .progressHum {
                fill: none;
                stroke: #3fa9ff;
                stroke-width: 12;
                stroke-linecap: round;
                stroke-dasharray: 251;
                stroke-dashoffset: 251;
                transition: 1s;
            }
            .progressCO2 {
                fill: none;
                stroke: #00d68f;
                stroke-width: 12;
                stroke-linecap: round;
                stroke-dasharray: 251;
                stroke-dashoffset: 251;
                transition: 1s;
            }
            .gaugeValue {
                text-align: center;
                font-size: 24px;
                font-weight: bold;
                margin-top: -15px;
            }
            .gaugeUnit {
                text-align: center;
                color: #9ca3af;
                font-size: 13px;
            }
            .footer {
                margin-top: 15px;
                text-align: center;
                color: #94a3b8;
                font-size: 12px;
            }
            .lastUpdate {
                margin-top: 6px;
                font-size: 11px;
            }
        </style>
    </head>

    <body>
        <div class="container">
            <h1>Indoor Air Quality</h1>
            <div class="grid">
                <div class="status Aman" id="statusBox">
                    <div class="statusTitle">Air Quality Status</div>
                    <div class="statusValue" id="statusText">AMAN</div>
                    <div class="confidence">
                        Confidence :
                        <span id="confidence">0%</span>
                    </div>
                </div>
                <div class="card">
                    <div class="label">Temperature</div>
                    <div class="value" id="temp">--</div>
                </div>
                <div class="card">
                    <div class="label">Humidity</div>
                    <div class="value" id="hum">--</div>
                </div>
                <div class="card">
                    <div class="label">CO₂</div>
                    <div class="value" id="co2">--</div>
                </div>
                <div class="card">
                    <div class="label">MQ135</div>
                    <div class="value" id="mq">--</div>
                </div>
                <div class="card full">
                    <div class="label">Temperature Gauge</div>
                    <div class="gaugeContainer">
                        <svg width="180" height="110">
                            <path class="track" d="M20 90 A60 60 0 0 1 160 90"/>
                            <path id="tempGauge" class="progressTemp" d="M20 90 A60 60 0 0 1 160 90"/>
                        </svg>
                    </div>
                    <div class="gaugeValue" id="tempGaugeValue">--</div>
                    <div class="gaugeUnit">°C</div>
                </div>
                <div class="card full">
                    <div class="label">Humidity Gauge</div>
                    <div class="gaugeContainer">
                        <svg width="180" height="110">
                            <path class="track" d="M20 90 A60 60 0 0 1 160 90"/>
                            <path id="humGauge" class="progressHum" d="M20 90 A60 60 0 0 1 160 90"/>
                        </svg>
                    </div>
                    <div class="gaugeValue" id="humGaugeValue">--</div>
                    <div class="gaugeUnit">%</div>
                </div>
                <div class="card full">
                    <div class="label">CO₂ Gauge</div>
                    <div class="gaugeContainer">
                        <svg width="180" height="110">
                            <path class="track" d="M20 90 A60 60 0 0 1 160 90"/>
                            <path id="co2Gauge" class="progressCO2" d="M20 90 A60 60 0 0 1 160 90"/>
                        </svg>
                    </div>
                    <div class="gaugeValue" id="co2GaugeValue">--</div>
                    <div class="gaugeUnit">ppm</div>
                </div>
            </div>
            <div class="footer">
                ESP32 Edge AI • Indoor Air Quality Monitoring
                <div class="lastUpdate">
                    Last Update :
                    <span id="updateTime">--:--:--</span>
                </div>
            </div>
        </div>

        <script>
            function setGauge(id, value, max) {
                let percent = value / max;
                if (percent > 1) percent = 1;
                if (percent < 0) percent = 0;
                const length = 251;
                const offset = length - (length * percent);
                document.getElementById(id).style.strokeDashoffset = offset;
            }

            function refreshData() {
                fetch('/data')
                    .then(r => r.json())
                    .then(d => {
                        document.getElementById("temp").innerHTML = d.temperature.toFixed(1) + " °C";
                        document.getElementById("hum").innerHTML = d.humidity.toFixed(1) + " %";
                        document.getElementById("co2").innerHTML = d.co2.toFixed(0) + " ppm";
                        document.getElementById("mq").innerHTML = d.mq135;
                        document.getElementById("tempGaugeValue").innerHTML = d.temperature.toFixed(1);
                        document.getElementById("humGaugeValue").innerHTML = d.humidity.toFixed(1);
                        document.getElementById("co2GaugeValue").innerHTML = d.co2.toFixed(0);
                        document.getElementById("confidence").innerHTML = (d.prob * 100).toFixed(1) + " %";
                        document.getElementById("statusText").innerHTML = d.status;

                        const box = document.getElementById("statusBox");
                        box.className = "status " + d.status;

                        setGauge("tempGauge", d.temperature, 50);
                        setGauge("humGauge", d.humidity, 100);
                        setGauge("co2Gauge", d.co2, 2000);

                        const now = new Date();
                        document.getElementById("updateTime").innerHTML = now.toLocaleTimeString();
                    })
                    .catch(err => console.log(err));
            }

            refreshData();
            setInterval(refreshData, 3000);
        </script>
    </body>
</html>
)rawliteral";

void handleRoot() {
  server.send_P(200, "text/html", INDEX_HTML);
}

void handleData() {
  String json = "{";
  json += "\"humidity\":" + String(lastHumidity, 2) + ",";
  json += "\"temperature\":" + String(lastTemperature, 2) + ",";
  json += "\"mq135\":" + String(lastMQ135Raw) + ",";
  json += "\"co2\":" + String(lastCO2ppm, 2) + ",";
  json += "\"status\":\"" + String(classLabels[currentStatus]) + "\",";
  json += "\"prob\":" + String(lastProb, 4);
  json += "}";
  server.send(200, "application/json", json);
}

void runSensingAndInference() {
  float humidity = dht.readHumidity();
  float temperature = dht.readTemperature();

  if (isnan(humidity) || isnan(temperature)) {
    Serial.println("Gagal membaca sensor DHT22!");
    return;
  }

  int mq135Raw = analogRead(MQ135_PIN);
  float co2ppm = mq135Sensor.getCorrectedPPM(temperature, humidity);

  if (isnan(co2ppm) || isinf(co2ppm)) {
    Serial.println("Peringatan: nilai CO2 tidak valid (NaN), cek wiring/kalibrasi MQ135. Fallback ke 0.");
    co2ppm = 0;
  }

  float rawInputs[NUM_INPUTS] = { humidity, temperature, (float)mq135Raw, co2ppm };
  float scaledInputs[NUM_INPUTS];

  for (int i = 0; i < NUM_INPUTS; i++) {
    scaledInputs[i] = (rawInputs[i] - scaler_mean[i]) / scaler_std[i];
    modelSetInput(scaledInputs[i], i);
  }

  if (!modelRunInference()) {
    Serial.println("Inferensi gagal dijalankan!");
    return;
  }

  float outputs[NUM_OUTPUTS];
  int predictedClass = 0;
  float maxProb = -1.0f;

  for (int i = 0; i < NUM_OUTPUTS; i++) {
    outputs[i] = modelGetOutput(i);
    if (outputs[i] > maxProb) {
      maxProb = outputs[i];
      predictedClass = i;
    }
  }

  currentStatus = predictedClass;
  lastHumidity = humidity;
  lastTemperature = temperature;
  lastMQ135Raw = mq135Raw;
  lastCO2ppm = co2ppm;
  lastProb = maxProb;

  Serial.print("Humidity: "); Serial.print(humidity);
  Serial.print(" | Temperature: "); Serial.print(temperature);
  Serial.print(" | MQ135 Raw: "); Serial.print(mq135Raw);
  Serial.print(" | CO2 (ppm): "); Serial.print(co2ppm);
  Serial.print(" | Status: "); Serial.print(classLabels[currentStatus]);
  Serial.print(" | Prob: "); Serial.println(maxProb, 4);
}

void updateActuators(unsigned long currentMillis) {
  switch (currentStatus) {
    case 0:
      digitalWrite(LED_PIN, HIGH);
      digitalWrite(BUZZER_PIN, LOW);
      break;

    case 1:
      if (currentMillis - lastBlinkMillis >= BLINK_SLOW_INTERVAL) {
        lastBlinkMillis = currentMillis;
        ledState = !ledState;
        digitalWrite(LED_PIN, ledState);
      }
      digitalWrite(BUZZER_PIN, LOW);
      break;

    case 2:
      if (currentMillis - lastBlinkMillis >= BLINK_FAST_INTERVAL) {
        lastBlinkMillis = currentMillis;
        ledState = !ledState;
        digitalWrite(LED_PIN, ledState);
        digitalWrite(BUZZER_PIN, ledState);
      }
      break;

    case 3:
      if (currentMillis - lastBlinkMillis >= BLINK_STROBE_INTERVAL) {
        lastBlinkMillis = currentMillis;
        ledState = !ledState;
        digitalWrite(LED_PIN, ledState);
      }
      digitalWrite(BUZZER_PIN, HIGH);
      break;
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }

  pinMode(LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  dht.begin();
  analogReadResolution(12);

  WiFi.softAP(AP_SSID, AP_PASSWORD);
  Serial.print("Access Point aktif. SSID: ");
  Serial.println(AP_SSID);
  Serial.print("Buka browser HP ke: http://");
  Serial.println(WiFi.softAPIP());

  server.on("/", handleRoot);
  server.on("/data", handleData);
  server.begin();
  Serial.println("Web server berjalan.");

  Serial.println("Menginisialisasi model TensorFlow Lite...");
  if (!modelInit(model_data, tensorArena, TENSOR_ARENA_SIZE)) {
    Serial.println("Gagal menginisialisasi model!");
    while (true) { delay(1000); }
  }
  Serial.println("Model berhasil diinisialisasi.");
}

void loop() {
  unsigned long currentMillis = millis();

  server.handleClient();

  if (currentMillis - lastInferenceMillis >= INFERENCE_INTERVAL) {
    lastInferenceMillis = currentMillis;
    runSensingAndInference();
  }

  updateActuators(currentMillis);
}
