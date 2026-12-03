"""
Tests for harness/exposure_regression.py. Run from agent/:  python harness/test_exposure_regression.py
(pytest-compatible, but pytest is not required.)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exposure_regression as er  # noqa: E402


def test_recovers_alpha_and_beta():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.02, 5000)
    y = 0.001 + 0.4 * x + rng.normal(0, 0.005, 5000)
    fit = er.ols_hac(y, x)
    assert abs(fit["beta"] - 0.4) < 0.01 and abs(fit["alpha"] - 0.001) < 2e-4
    assert fit["p_alpha"] < 1e-6 and 0.7 < fit["r2"] < 0.9


def test_holding_a_fixed_share_earns_no_alpha():
    x = np.random.default_rng(1).normal(0.002, 0.02, 89)
    fit = er.ols_hac(0.5 * x, x)  # half in SPY, half in cash earning nothing
    assert math.isclose(fit["beta"], 0.5) and abs(fit["alpha"]) < 1e-12 and math.isclose(fit["r2"], 1.0)


def test_lags_only_widen_errors_for_autocorrelated_residuals():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.02, 400)
    e = np.convolve(rng.normal(0, 0.01, 403), np.ones(4) / 2, mode="valid")  # MA(3) noise
    no_lag, four = er.ols_hac(0.3 * x + e, x, lags=0), er.ols_hac(0.3 * x + e, x, lags=4)
    assert four["p_alpha"] >= no_lag["p_alpha"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
