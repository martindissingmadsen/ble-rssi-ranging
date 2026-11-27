"""Checks that analysis.py is correct, using inputs with a known answer.

Usage:  python3 test_analysis.py        (also works with pytest)
"""
import os
import tempfile

import numpy as np

import analysis as an
import synth


def test_fit_recovers_noise_free_model():
    d = np.array([0.5, 1, 2, 4, 8])
    A, n = an.fit_model(d, -55 - 10 * 2.2 * np.log10(d))
    assert abs(A + 55) < 1e-9 and abs(n - 2.2) < 1e-9


def test_to_distance_inverts_model():
    d = np.array([0.5, 1, 3, 10])
    assert np.allclose(an.to_distance(-55 - 10 * 2.2 * np.log10(d), -55, 2.2), d)


def test_filters_same_length_and_causal():
    x = np.arange(100, dtype=float)
    for name, f in an.FILTERS.items():
        y = f(x, 11)
        assert len(y) == 90, name
        # Causal: changing a future sample must not change earlier outputs.
        x2 = x.copy()
        x2[-1] = 1e6
        assert np.allclose(f(x2, 11)[:-1], y[:-1]), name


def test_filters_leave_constant_signal_unchanged():
    for name, f in an.FILTERS.items():
        assert np.allclose(f(np.full(50, -60.0), 11), -60.0), name


def test_savgol_follows_a_quadratic_exactly():
    t = np.arange(40, dtype=float)
    x = 0.01 * t ** 2 - 0.5 * t - 50
    assert np.allclose(an.savgol(x, 11), x[10:])     # order-2 fit at the newest sample


def test_median_ignores_a_spike_but_mean_does_not():
    x = np.full(21, -60.0)
    x[10] = -100.0
    assert np.allclose(an.median_filter(x, 11), -60.0)
    assert an.mean_filter(x, 11).min() < -63


def test_accuracy_percentiles():
    est = np.arange(1, 101, dtype=float)      # errors 1..100 against a true value of 0
    p90, p95 = an.accuracy(est, 0.0)
    assert abs(p90 - 90.1) < 1e-9 and abs(p95 - 95.05) < 1e-9


def _synthetic_segments():
    rows = synth.generate(np.random.default_rng(synth.SEED))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.csv")
        with open(path, "w") as f:
            f.write("millis,distance_m,run,rssi\n")
            f.writelines(f"{t},{d},{r},{x}\n" for t, d, r, x in rows)
        return an.load(path)


def test_load_drops_duplicates_and_splits_runs():
    segments, dropped = _synthetic_segments()
    assert dropped == 2 * synth.N_DUPLICATES
    assert len(segments) == 2 * len(synth.DISTANCES)
    assert all(len(t) == synth.SAMPLES for t, _ in segments.values())


def test_calibration_recovers_synthetic_truth():
    segments, _ = _synthetic_segments()
    A_expected, n_expected = synth.expected_fit()
    A, n, r2, sigma = an.calibrate(segments, "raw", 1)
    assert abs(A - A_expected) < 0.3, A
    assert abs(n - n_expected) < 0.05, n


def test_theory_bound_matches_simulation():
    rng = np.random.default_rng(0)
    d, sigma, n = 5.0, 3.5, 2.2
    est = d * 10 ** (rng.normal(0, sigma, 200_000) / (10 * n))
    assert abs(an.theory_bound(d, sigma, n, 95) - np.percentile(np.abs(est - d), 95)) < 0.05


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, test in tests:
        test()
        print(f"ok  {name}")
    print(f"\nAll {len(tests)} tests passed")
