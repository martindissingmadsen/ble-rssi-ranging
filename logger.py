"""Logs RSSI from the receiver board to data/measurements.csv.

Usage:  python3 logger.py <distance_m> <cal|test> [samples]     e.g.  python3 logger.py 2 cal 300
Close PlatformIO's Serial Monitor first, only one program can use the port.
Columns: millis (board time), distance_m, run, rssi
"""
import csv, glob, os, sys
import serial

distance = float(sys.argv[1])
run = sys.argv[2]
if run not in ("cal", "test"):
    sys.exit("run must be 'cal' or 'test'")
samples = int(sys.argv[3]) if len(sys.argv) > 3 else 300
port = glob.glob("/dev/cu.usbserial*")[0]
path = "data/measurements.csv"

os.makedirs("data", exist_ok=True)
new_file = not os.path.exists(path)

with serial.Serial(port, 115200, timeout=2) as ser, open(path, "a", newline="") as f:
    ser.reset_input_buffer()  # drop lines the Mac buffered before we started
    out = csv.writer(f)
    if new_file:
        out.writerow(["millis", "distance_m", "run", "rssi"])
    n, last = 0, None
    while n < samples:
        line = ser.readline().decode(errors="ignore").strip()
        try:
            millis, rssi = map(int, line.split(","))
        except ValueError:
            continue  # boot messages and half lines
        if millis == last:
            continue  # the Mac's serial driver sometimes repeats a line many times
        last = millis
        out.writerow([millis, distance, run, rssi])
        n += 1
        print(f"\r{n}/{samples}  rssi={rssi} dBm", end="", flush=True)
print(f"\nSaved to {path}")
