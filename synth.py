"""Synthetic RSSI data with known true parameters, in the same format as logger.py.

Used to check that analysis.py recovers the truth before trusting it on real data.

Usage:  python3 synth.py [path]        default path: data/synthetic.csv
Columns: millis, distance_m, run, rssi
"""
import csv
import os
import sys

import numpy as np

# The truth the analysis should recover.
A = -55.0          # RSSI at 1 m [dBm]
N = 2.2            # path loss exponent
SIGMA = 3.5        # Gaussian noise [dB]
CHANNEL_OFFSETS = [0.0, -3.0, 2.0]   # the 3 BLE advertising channels fade differently [dB]
SPIKE_PROB = 0.01  # fraction of samples hit by a deep fade
SPIKE_DB = (20.0, 40.0)              # size of a deep fade [dB]

DISTANCES = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10]
SAMPLES = 2000     # per distance and run (~1 minute at ~35 samples/s)
N_DUPLICATES = 50  # repeated rows per run, like the Mac serial driver produces
SEED = 42


def generate(rng):
    rows = []
    t = int(rng.integers(5_000, 20_000))
    for run in ("cal", "test"):
        run_rows = []
        for d in DISTANCES:
            t += 30_000  # time to move the boards
            for _ in range(SAMPLES):
                t += 20 + int(rng.exponential(8.0))        # 20 ms advertising interval + missed packets
                x = A - 10 * N * np.log10(d)
                x += rng.choice(CHANNEL_OFFSETS) + rng.normal(0.0, SIGMA)
                if rng.random() < SPIKE_PROB:
                    x -= rng.uniform(*SPIKE_DB)
                run_rows.append((t, d, run, int(round(x))))
        # Insert repeated rows at random places, to test duplicate removal.
        for i in sorted(rng.choice(len(run_rows), N_DUPLICATES, replace=False), reverse=True):
            run_rows.insert(i + 1, run_rows[i])
        rows += run_rows
    return rows


def expected_fit():
    """What a least-squares fit on raw samples should give: noise and channel
    offsets average out, except their mean, and spikes pull the mean down a little."""
    mean_offset = np.mean(CHANNEL_OFFSETS) - SPIKE_PROB * np.mean(SPIKE_DB)
    return A + mean_offset, N


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic.csv"
    rows = generate(np.random.default_rng(SEED))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["millis", "distance_m", "run", "rssi"])
        out.writerows(rows)
    a, n = expected_fit()
    print(f"Wrote {len(rows)} rows to {path}")
    print(f"Truth: A = {A} dBm, n = {N}, sigma = {SIGMA} dB  (raw fit should give A ~ {a:.2f}, n ~ {n})")
