"""RSSI distance estimation: calibration, filtering and accuracy.

Usage:  python3 analysis.py data/los.csv                        line of sight, cal + test
        python3 analysis.py data/person.csv --cal data/los.csv  obstructed test, line-of-sight calibration
        python3 analysis.py data/synthetic.csv                  check against known truth, see synth.py

Input columns (from logger.py): millis, distance_m, run, rssi      run is "cal" or "test"
Output: results/<name>/fit.csv, results/<name>/accuracy.csv and figures/<name>/*.png

Model (log-distance path loss):  rssi = A - 10 * n * log10(d)
  A = RSSI at 1 m,  n = path loss exponent (about 2 in free space, 2-4 indoors)

Method, per filter (raw, mean, median, Savitzky-Golay):
  1. filter every distance's samples with a causal sliding window (same length for all filters)
  2. fit A and n on the filtered "cal" run
  3. convert the filtered "test" run to distances and measure |estimate - true distance|
  4. report the 90 % and 95 % error bounds per distance
"""
import csv
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs
from scipy.stats import norm

WINDOW_S = 1.0     # filter window length in seconds (the latency a real-time system would accept)
SG_ORDER = 2       # Savitzky-Golay polynomial order
SWEEP_S = [0.15, 0.3, 0.6, 1.0, 1.5, 3.0]   # window lengths for the window-size figure

# ---------------------------------------------------------------- loading

def load(path):
    """Read the CSV into {(run, distance): (millis, rssi)} sorted by time.

    Rows with the same (run, distance, millis) are dropped: the Mac's serial driver
    can repeat lines, and two real samples never share a millisecond.
    Returns (segments, number of dropped duplicates)."""
    seen, rows, dropped = set(), {}, 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["run"], float(r["distance_m"]), int(r["millis"]))
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            rows.setdefault(key[:2], []).append((key[2], int(r["rssi"])))
    segments = {}
    for seg, samples in sorted(rows.items()):
        samples.sort()
        millis, rssi = np.array(samples).T
        segments[seg] = (millis, rssi.astype(float))
    return segments, dropped


def sanity_report(segments, dropped):
    """Print per-segment sample counts, rate, gaps and RSSI range. Check this first on new data."""
    print(f"Dropped {dropped} duplicate rows\n")
    print(f"{'run':<5}{'dist':>6}{'n':>7}{'secs':>7}{'rate/s':>8}{'maxgap':>8}{'min':>6}{'median':>8}{'max':>6}")
    for (run, d), (t, x) in segments.items():
        secs = (t[-1] - t[0]) / 1000 if len(t) > 1 else 0.0
        rate = (len(t) - 1) / secs if secs else 0.0
        gap = int(np.diff(t).max()) if len(t) > 1 else 0
        print(f"{run:<5}{d:>6g}{len(t):>7}{secs:>7.1f}{rate:>8.1f}{gap:>8}"
              f"{x.min():>6.0f}{np.median(x):>8.1f}{x.max():>6.0f}")
    print()


def sample_rate(segments):
    """Median samples per second over all segments."""
    rates = [(len(t) - 1) / ((t[-1] - t[0]) / 1000) for t, _ in segments.values() if len(t) > 1]
    return float(np.median(rates))


def window_samples(rate, seconds):
    """Window length in samples: odd (so the median is a real sample) and > SG_ORDER."""
    w = int(round(rate * seconds))
    return max(w | 1, SG_ORDER + 3)

# ---------------------------------------------------------------- model

def fit_model(d, rssi):
    """Least-squares fit of rssi = A - 10 n log10(d). Returns (A, n)."""
    slope, A = np.polyfit(np.log10(d), rssi, 1)
    return A, -slope / 10


def fit_quality(d, rssi, A, n):
    """R^2 and residual standard deviation (dB) of a fit."""
    residual = rssi - (A - 10 * n * np.log10(d))
    r2 = 1 - residual.var() / np.var(rssi)
    return r2, residual.std()


def to_distance(rssi, A, n):
    """Invert the model: d = 10 ** ((A - rssi) / (10 * n))."""
    return 10 ** ((A - np.asarray(rssi)) / (10 * n))

# ---------------------------------------------------------------- filters
# All filters are causal: output i uses samples i-w+1 .. i only, like a real-time
# system. All return len(x) - w + 1 values, aligned to the last sample of each window,
# so every filter is evaluated on exactly the same time points.

def _windows(x, w):
    return sliding_window_view(np.asarray(x, dtype=float), w)


def raw(x, w):
    """No filtering; trimmed to the same time points as the filters."""
    return np.asarray(x, dtype=float)[w - 1:]


def mean_filter(x, w):
    return _windows(x, w).mean(axis=1)


def median_filter(x, w):
    return np.median(_windows(x, w), axis=1)


def savgol(x, w):
    """Fit a polynomial of order SG_ORDER to each window by least squares and take
    its value at the newest sample."""
    return _windows(x, w) @ savgol_coeffs(w, SG_ORDER, pos=w - 1, use="dot")


FILTERS = {"raw": raw, "mean": mean_filter, "median": median_filter, "savgol": savgol}
LABELS = {"raw": "Raw", "mean": "Mean", "median": "Median", "savgol": "Savitzky–Golay"}

# ---------------------------------------------------------------- evaluation

def accuracy(estimated, true):
    """Absolute error at 90 % and 95 % confidence: the bounds that 90 % / 95 % of the
    estimates fall within."""
    err = np.abs(estimated - true)
    return np.percentile(err, 90), np.percentile(err, 95)


def filtered(segments, run, method, w):
    """Concatenate the filtered samples of one run. Returns (true distance, filtered rssi)."""
    ds, xs = [], []
    for (r, d), (_, x) in segments.items():
        if r == run and len(x) >= w:
            y = FILTERS[method](x, w)
            ds.append(np.full(len(y), d))
            xs.append(y)
    return np.concatenate(ds), np.concatenate(xs)


def calibrate(segments, method, w, run="cal"):
    """Fit A and n on the filtered calibration run. Returns (A, n, R^2, sigma)."""
    d, x = filtered(segments, run, method, w)
    A, n = fit_model(d, x)
    return (A, n, *fit_quality(d, x, A, n))


def evaluate(segments, method, w, A, n, run="test"):
    """Per-distance error statistics for one filter. Returns a list of dicts."""
    d_all, x_all = filtered(segments, run, method, w)
    rows = []
    for d in np.unique(d_all):
        est = to_distance(x_all[d_all == d], A, n)
        p90, p95 = accuracy(est, d)
        rows.append(dict(method=method, distance_m=d, samples=len(est),
                         median_estimate=np.median(est), bias=np.mean(est - d),
                         median_error=np.median(np.abs(est - d)), p90=p90, p95=p95))
    return rows


def theory_bound(d, sigma, n, q):
    """Error bound at confidence q (%) if the RSSI noise were Gaussian with std sigma (dB):
    the estimate is d * 10^(e / (10 n)) with e ~ N(0, sigma)."""
    z = norm.ppf(np.linspace(0.0005, 0.9995, 4000))           # evenly spaced quantiles of N(0, 1)
    relative = np.percentile(np.abs(10 ** (z * sigma / (10 * n)) - 1), q)
    return relative * np.asarray(d, dtype=float)               # the error bound scales with distance


def noise_sigma(segments, run="cal"):
    """Sample-to-sample RSSI noise (dB), pooled over distances: 1.4826 * median absolute
    deviation around each distance's median. Unlike the fit residual it excludes the fixed
    multipath offset at each distance, and the MAD is not inflated by deep-fade spikes."""
    dev = [x - np.median(x) for (r, _), (_, x) in segments.items() if r == run]
    return 1.4826 * float(np.median(np.abs(np.concatenate(dev))))

# ---------------------------------------------------------------- figures
# Palette: categorical slots 1-4 in fixed order, one per method; validated for colour-vision
# deficiency. Every series also has its own marker and a legend entry, so colour is never
# the only cue (yellow and aqua are low-contrast on white).

COLORS = {"raw": "#2a78d6", "mean": "#eb6834", "median": "#1baf7a", "savgol": "#eda100"}
MARKERS = {"raw": "o", "mean": "s", "median": "D", "savgol": "^"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _style(plt):
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 5,
    })


def plot_timeseries(segments, w, path, seconds=20):
    """F1: raw and filtered RSSI over time at two distances (calibration run)."""
    import matplotlib.pyplot as plt
    cal = sorted(d for r, d in segments if r == "cal")
    shown = sorted({1.0 if 1.0 in cal else cal[0], max(cal)})   # a near and the farthest distance
    fig, axes = plt.subplots(len(shown), 1, figsize=(6.3, 2.2 * len(shown)), sharex=True, squeeze=False)
    for ax, d in zip(axes[:, 0], shown):
        t, x = segments[("cal", d)]
        t = (t - t[0]) / 1000
        keep = t <= seconds
        ax.plot(t[keep], x[keep], color=COLORS["raw"], lw=0.6, alpha=0.55, label=LABELS["raw"])
        tw = t[w - 1:]
        keep_w = tw <= seconds
        for m in ("mean", "median", "savgol"):
            ax.plot(tw[keep_w], FILTERS[m](x, w)[keep_w], color=COLORS[m], label=LABELS[m])
        ax.set_title(f"{d:g} m", loc="left")
        ax.set_ylabel("RSSI (dBm)")
    axes[-1, 0].set_xlabel("Time (s)")
    axes[0, 0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(segments, A, n, path):
    """F2: calibration data (median and 5-95 % range per distance) with the fitted model."""
    import matplotlib.pyplot as plt
    ds = sorted(d for r, d in segments if r == "cal")
    stats = np.array([np.percentile(segments[("cal", d)][1], [5, 50, 95]) for d in ds])
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    ax.errorbar(ds, stats[:, 1], yerr=[stats[:, 1] - stats[:, 0], stats[:, 2] - stats[:, 1]],
                fmt="o", color=COLORS["raw"], ecolor=COLORS["raw"], elinewidth=1.2, capsize=0,
                label="Measured: median and 5–95 % range")
    dd = np.geomspace(min(ds) * 0.8, max(ds) * 1.2, 200)
    ax.plot(dd, A - 10 * n * np.log10(dd), color=INK2, lw=1.5,
            label=f"Fit: A = {A:.1f} dBm, n = {n:.2f}")
    ax.set_xscale("log")
    ax.set_xticks(ds, [f"{d:g}" for d in ds])
    ax.minorticks_off()
    ax.set_xlabel("Distance (m, log scale)")
    ax.set_ylabel("RSSI (dBm)")
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def plot_accuracy(rows, sigma_raw, n_raw, path):
    """F3 (main result): 90 % and 95 % error bounds vs distance, one line per filter,
    plus the Gaussian-noise prediction for raw data."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, q, key in zip(axes, (90, 95), ("p90", "p95")):
        for m in FILTERS:
            pts = [(r["distance_m"], r[key]) for r in rows if r["method"] == m]
            d, e = np.array(pts).T
            ax.plot(d, e, color=COLORS[m], marker=MARKERS[m], label=LABELS[m])
        ax.plot(d, theory_bound(d, sigma_raw, n_raw, q), color=MUTED, ls="--", lw=1.2,
                label=f"Raw, prediction from noise alone (σ = {sigma_raw:.1f} dB)")
        ax.set_title(f"{q} % confidence", loc="left")
        ticks = [x for x in d if x >= 1]          # 0.5 and 1 would collide; the 0.5 m point is still drawn
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        ax.set_xlabel("True distance (m)")
    axes[0].set_ylabel("Error bound (m)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path)
    plt.close(fig)


def plot_window_sweep(sweep, path):
    """F4: mean 95 % error bound (over all distances) vs window length."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for m in FILTERS:
        s, e = np.array(sweep[m]).T
        ax.plot(s, e, color=COLORS[m], marker=MARKERS[m], label=LABELS[m])
    ax.axvline(WINDOW_S, color=MUTED, ls=":", lw=1)
    ax.set_xlabel("Window length (s)")
    ax.set_ylabel("Mean 95 % error bound (m)")
    ax.set_ylim(bottom=0)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.savefig(path)
    plt.close(fig)

# ---------------------------------------------------------------- main

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main(path, cal_path=None):
    """Analyse one data file. With cal_path, A and n are fitted on the 'cal' run of that
    file instead (e.g. evaluate obstructed data with the line-of-sight calibration)."""
    name = os.path.splitext(os.path.basename(path))[0]
    results_dir, figures_dir = os.path.join("results", name), os.path.join("figures", name)
    segments, dropped = load(path)
    if cal_path:
        cal_segments, cal_dropped = load(cal_path)
        segments = {k: v for k, v in segments.items() if k[0] != "cal"}
        segments.update({k: v for k, v in cal_segments.items() if k[0] == "cal"})
        segments = dict(sorted(segments.items()))
        dropped += cal_dropped
        print(f"Calibration from {cal_path}, test from {path}")
    sanity_report(segments, dropped)
    if not any(r == "cal" for r, _ in segments):
        sys.exit("No 'cal' run to fit A and n on - pass one with --cal <file>")

    runs = {r for r, _ in segments}
    test_run = "test" if "test" in runs else "cal"
    if test_run == "cal":
        print("WARNING: no 'test' run - evaluating on the calibration data (results will be optimistic)\n")

    rate = sample_rate(segments)
    w = window_samples(rate, WINDOW_S)
    print(f"Sample rate {rate:.1f}/s -> window {w} samples ({WINDOW_S:g} s)\n")

    fits, rows = [], []
    for m in FILTERS:
        A, n, r2, sigma = calibrate(segments, m, w)
        fits.append(dict(method=m, A=A, n=n, r2=r2, sigma_db=sigma))
        rows += evaluate(segments, m, w, A, n, run=test_run)

    print(f"{'filter':<8}{'A (dBm)':>9}{'n':>7}{'R^2':>7}{'sigma':>7}")
    for f in fits:
        print(f"{f['method']:<8}{f['A']:>9.2f}{f['n']:>7.3f}{f['r2']:>7.3f}{f['sigma_db']:>7.2f}")
    print(f"\nError bounds on the '{test_run}' run, metres (90 % / 95 %):")
    print(f"{'dist':>6}" + "".join(f"{m:>16}" for m in FILTERS))
    for d in sorted({r["distance_m"] for r in rows}):
        cells = [next(r for r in rows if r["method"] == m and r["distance_m"] == d) for m in FILTERS]
        print(f"{d:>6g}" + "".join(f"{c['p90']:>8.2f}/{c['p95']:<7.2f}" for c in cells))

    sweep = {m: [] for m in FILTERS}
    for s in SWEEP_S:
        ws = window_samples(rate, s)
        for m in FILTERS:
            A, n, *_ = calibrate(segments, m, ws)
            sweep[m].append((s, np.mean([r["p95"] for r in evaluate(segments, m, ws, A, n, run=test_run)])))

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    write_csv(os.path.join(results_dir, "fit.csv"), fits)
    write_csv(os.path.join(results_dir, "accuracy.csv"), rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    raw_fit = fits[0]
    plot_timeseries(segments, w, os.path.join(figures_dir, "f1_timeseries.png"))
    plot_calibration(segments, raw_fit["A"], raw_fit["n"], os.path.join(figures_dir, "f2_calibration.png"))
    plot_accuracy(rows, noise_sigma(segments), raw_fit["n"], os.path.join(figures_dir, "f3_accuracy.png"))
    plot_window_sweep(sweep, os.path.join(figures_dir, "f4_window_sweep.png"))
    print(f"\nSaved {results_dir}/fit.csv, {results_dir}/accuracy.csv and figures in {figures_dir}/")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="RSSI distance estimation analysis. "
                                "Writes results/<name>/ and figures/<name>/ for data file <name>.csv")
    p.add_argument("path", nargs="?", default="data/measurements.csv", help="data file (cal and/or test runs)")
    p.add_argument("--cal", help="take the calibration run from this file instead")
    args = p.parse_args()
    main(args.path, args.cal)
