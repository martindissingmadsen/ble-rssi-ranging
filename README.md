# BLE RSSI distance estimation

Source code for the *Distributed Systems* project P2: Positioning (Aarhus University, team 5).
It estimates the distance between two ESP32 boards from Bluetooth Low Energy signal strength (RSSI),
and compares mean, median and Savitzky–Golay filters at the 90 % and 95 % levels.

## Files

| File | What it does |
|---|---|
| `src/main.cpp`, `platformio.ini` | Firmware for both boards. The transmitter advertises every 20 ms at +9 dBm; the receiver prints `millis,rssi` for every advertisement. |
| `logger.py` | Records readings from the receiver over USB into `data/measurements.csv`. |
| `analysis.py` | Filters, calibrates the log-distance model and computes the 90 % / 95 % error bounds per distance. |
| `data/los.csv`, `data/person.csv` | Our measurements: line of sight (calibration + test) and a person in the path (test). |
| `synth.py`, `test_analysis.py` | Synthetic data with known parameters, and unit tests for the analysis. |

## Usage

Install the Python packages:

```bash
pip install -r requirements.txt
```

Flash the boards with PlatformIO:

```bash
pio run -e sender -t upload      # transmitter
pio run -e receiver -t upload    # receiver
```

Record 300 readings at a distance, as a calibration or test run (the receiver must be connected over USB):

```bash
python3 logger.py 2.0 cal 300
```

Reproduce the results in the report (writes `results/` and `figures/`):

```bash
python3 analysis.py data/los.csv
python3 analysis.py data/person.csv --cal data/los.csv
```

Run the tests:

```bash
python3 test_analysis.py
```
