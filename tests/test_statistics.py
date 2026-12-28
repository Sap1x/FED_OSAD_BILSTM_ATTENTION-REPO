import math

import numpy as np
import pytest

from fedevt.evaluation import metrics, ranking
from fedevt.evt import Reservoir, blend, calibrate, cutoff, fit_pwm, fuse, release


@pytest.mark.parametrize(
    "p,expected", [(0.05, 1.0043), (0.02, 1.6530), (0.01, 2.4009), (0.005, 3.4799), (0.001, 8.1994)]
)
def test_historical_threshold_equation(p, expected):
    # Rounded parameters from the supplied centralized example.
    assert cutoff(0.68505, 0.52883, 0.38137, 0.1, p) == pytest.approx(expected, abs=0.0002)


def test_one_sided_exponential_limit_and_bounds():
    assert cutoff(1, 0, 2, 0.1, 0.01) == pytest.approx(1 + 2 * math.log(10))
    assert cutoff(1, -0.1, 2, 0.1, 0.01) < 21
    with pytest.raises(ValueError):
        cutoff(0, 1, 2, 0.01, 0.05)


def test_pwm_recovers_quantiles_and_support():
    u = (np.arange(10000) + 0.5) / 10000
    values = 2 * ((1 - u) ** (-0.2) - 1) / 0.2
    shape, scale = fit_pwm(values)
    assert shape == pytest.approx(0.2, abs=0.003)
    assert scale == pytest.approx(2, abs=0.005)
    with pytest.raises(ValueError):
        fit_pwm(np.ones(100))


def test_thin_tied_tail_uses_explicit_fallback():
    f = calibrate(np.r_[np.arange(81.0), np.full(19, 81)])
    assert f["fallback"] and f["local"] == f["empirical"]
    assert f["m"] == 0 and release(f) == {"m": 0, "r": {}}
    with pytest.raises(ValueError):
        calibrate(np.ones(200))


def test_blending_is_leave_one_out_and_scale_aware():
    fit = calibrate(np.random.default_rng(23).exponential(size=4000))
    assert fit["fallback"] is None
    other = {"m": 150, "r": {"1%": 3.0, "5%": 0.5}}
    cut, reason = blend(fit, [other, other], 30)
    assert reason is None
    w = fit["m"] / (fit["m"] + 30)
    assert cut["1%"] == pytest.approx(
        w * fit["local"]["1%"] + (1 - w) * (fit["u"] + 3 * fit["scale"])
    )
    assert blend(fit, [other], 30)[0] == fit["local"]


def test_fusion_and_bounded_sampling():
    assert fuse(np.array([[8, 4]]), dict(mean=[0, 0], std=[1, 1]))[0] == pytest.approx(6.8)
    a, b = Reservoir(120, 2), Reservoir(120, 2)
    for x in np.arange(1000).reshape(50, 20):
        a.add(x)
    b.add(np.arange(1000))
    assert a.seen == 1000 and a.values().shape == (120, 1)
    np.testing.assert_array_equal(np.sort(a.values()[:, 0]), np.sort(b.values()[:, 0]))


def test_metrics_do_not_treat_missing_attacks_as_success():
    assert metrics(0, 2, 40, 0)["recall"] is None
    assert metrics(0, 0, 98, 2)["balanced_accuracy"] == 0.5
    assert metrics(0, 0, 98, 2)["accuracy"] == 0.98
    assert ranking(np.array([1, 0]), np.array([0, 1]))["auroc"] == 1
    assert ranking(np.array([0, 8]), np.array([0, 8]))["auroc"] == 0.5
