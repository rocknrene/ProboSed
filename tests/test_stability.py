"""Tests for probosed.slope.stability."""
import warnings
import numpy as np
import pytest
from probosed.slope.stability import (
    run_ensemble, threshold_from_fpi, threshold_from_vcd, ensemble_spread_growth,
    calculate_lyapunov, finite_time_lyapunov, barrier_height, stationary_covariance,
    failure_probability_curve, catalog_failure_probability,
)

COMMON = dict(T=10.0, dt=0.01, sigma_s=0.5, k_f=1.0, slip_mag=3.0, mainshock_t=5.0, seed=42)
# sigma_q values derived in Stochastic_Slope_Stability.ipynb Cell 5 from site Vp
SITES = {
    "405": dict(gamma=1.0, sigma_q=0.6,   saved=(0.820, 0.958, 0.0897)),
    "386": dict(gamma=1.5, sigma_q=0.659, saved=(0.852, 0.959, 0.0698)),
    "308": dict(gamma=0.6, sigma_q=0.632, saved=(0.857, 0.966, 0.1118)),
}


@pytest.mark.parametrize("site", SITES)
def test_published_numbers_reproduce(site):
    """Defaults (q0=0, bridge=False) reproduce the saved Colab run exactly."""
    p = SITES[site]
    kw = dict(COMMON, gamma=p["gamma"], sigma_q=p["sigma_q"], threshold=threshold_from_fpi(1))
    _, _, ps, _ = run_ensemble(N_paths=5000, alpha=0.0, **kw)
    qc, _, pc, _ = run_ensemble(N_paths=5000, alpha=0.5, **kw)
    sr, _ = ensemble_spread_growth(qc, 0.01, 0.01)
    assert (round(ps, 3), round(pc, 3), round(sr, 4)) == p["saved"]


def test_passive_margin_without_earthquake():
    """Ursa with no fault coupling and no pulse: intact-fabric P is ~0.012, not 0.11."""
    kw = dict(COMMON, gamma=0.6, sigma_q=0.632, threshold=threshold_from_fpi(3), slip_mag=0.0)
    _, _, p_quiet, _ = run_ensemble(N_paths=5000, alpha=0.0, **kw)
    _, _, p_tohoku, _ = run_ensemble(N_paths=5000, alpha=0.5, **dict(kw, slip_mag=3.0))
    assert round(p_quiet, 3) == 0.012 and p_tohoku > 0.1


@pytest.mark.parametrize("site", SITES)
def test_true_lyapunov_is_negative_and_exact(site):
    p = SITES[site]
    le = finite_time_lyapunov(gamma=p["gamma"], sigma_q=p["sigma_q"], alpha=0.5, k_f=1.0)
    assert not le["chaotic"]
    assert le["analytic"] == max(-p["gamma"], -1.0)
    assert abs(le["numeric"] - le["analytic"]) < 0.05


def test_old_lyapunov_warns_and_ignores_threshold():
    kw = dict(COMMON, gamma=1.0, sigma_q=0.6, alpha=0.5)
    q1, _, _, _ = run_ensemble(N_paths=2000, threshold=0.667, **kw)
    q2, _, _, _ = run_ensemble(N_paths=2000, threshold=1.0, **kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a, _ = calculate_lyapunov(q1, 0.01)
    assert any(issubclass(x.category, DeprecationWarning) for x in w)
    assert a > 0                                   # positive for any parameters
    assert a == ensemble_spread_growth(q2, 0.01)[0]  # threshold never used


def test_barrier_tracks_failure_rate():
    """ln(rate) + B stays nearly constant as the threshold rises (rate ~ exp(-B))."""
    vals = []
    for th in (1.0, 1.2, 1.4):
        q, _, _, _ = run_ensemble(N_paths=4000, alpha=0.0, threshold=th,
                                  **dict(COMMON, gamma=1.0, sigma_q=0.6, T=40.0))
        crossed = (q > th).any(axis=0).mean()
        vals.append(np.log(-np.log(1 - crossed) / 40.0) + barrier_height(th, 1.0, 0.6))
    assert max(vals) - min(vals) < 0.5
    assert barrier_height(2 / 3, 1.0, 0.6) == pytest.approx(1.2346, abs=1e-3)


def test_p_fail_depends_on_run_length():
    kw = dict(COMMON, gamma=1.0, sigma_q=0.6, threshold=threshold_from_fpi(1))
    p5 = run_ensemble(N_paths=3000, alpha=0.0, **dict(kw, T=5.0, mainshock_t=2.5))[2]
    p20 = run_ensemble(N_paths=3000, alpha=0.0, **dict(kw, T=20.0))[2]
    assert p20 - p5 > 0.3


def test_failure_curve_ends_at_p_fail():
    q, _, p, _ = run_ensemble(N_paths=2000, alpha=0.5, threshold=0.667, **dict(COMMON, gamma=1.0, sigma_q=0.6))
    c = failure_probability_curve(q, 0.667)
    assert c[-1] == pytest.approx(p) and np.all(np.diff(c) >= 0)


def test_bridge_converges_in_dt():
    kw = dict(COMMON, gamma=1.0, sigma_q=0.6, threshold=1.0, alpha=0.0, N_paths=4000)
    coarse_raw = run_ensemble(**dict(kw, dt=0.02))[2]
    coarse_br = run_ensemble(**dict(kw, dt=0.02), bridge=True)[2]
    fine_br = run_ensemble(**dict(kw, dt=0.0025), bridge=True)[2]
    assert abs(coarse_br - fine_br) < abs(coarse_raw - fine_br)


def test_q0_settled_matches_stationary_spread():
    cov = stationary_covariance(1.0, 1.0, 0.5, 0.6, 0.5)
    q, s, _, _ = run_ensemble(N_paths=20000, T=0.01, alpha=0.5, threshold=9.0, q0="settled",
                              **{k: v for k, v in COMMON.items() if k != "T"}, gamma=1.0, sigma_q=0.6)
    assert np.var(q[0]) == pytest.approx(cov[1, 1], rel=0.05)
    assert np.var(s[0]) == pytest.approx(cov[0, 0], rel=0.05)


def test_q0_does_not_change_noise():
    kw = dict(COMMON, gamma=1.0, sigma_q=0.6, alpha=0.0, threshold=9.0, N_paths=50)
    a = run_ensemble(**kw)[0]
    b = run_ensemble(**kw, q0=0.3)[0]
    # same kicks: the difference is the start decaying as (1 - gamma dt)^n
    assert np.allclose(b - a, 0.3 * (1 - 0.01) ** np.arange(a.shape[0])[:, None])
    assert (b - a)[-1, 0] == pytest.approx(0.3 * np.exp(-10), abs=1e-4)


def test_catalog_probability_is_weighted_mean():
    fpi = [1, 1, 1, 3, np.nan]
    r = catalog_failure_probability(fpi, alpha=0.5, N_paths=2000, **dict(COMMON, gamma=1.0, sigma_q=0.6))
    assert r["n_records"] == 4
    assert r["p_fail"] == pytest.approx((3 * r["by_fpi"][1.0] + r["by_fpi"][3.0]) / 4)


def test_threshold_mappings_agree_and_clip():
    assert np.allclose(threshold_from_fpi([0, 1, 2, 3, 4, -1]), [0, 2 / 3, 4 / 3, 2, 2, 0])
    assert np.allclose(threshold_from_vcd([0, 1, 2, 3]), threshold_from_fpi([0, 1, 2, 3]))
