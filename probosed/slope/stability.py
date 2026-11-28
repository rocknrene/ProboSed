"""
probosed.slope.stability
========================
Stochastic slope stability model: coupled Ornstein-Uhlenbeck slope and
fault-slip processes, first-passage failure, and diagnostics.

Provides:
  - run_ensemble()     : vectorized Ornstein-Uhlenbeck ensemble simulation
  - finite_time_lyapunov(): maximal Lyapunov exponent (twin trajectories, same noise)
  - ensemble_spread_growth(): growth rate of the ensemble's spread (independent paths)
  - stationary_covariance(): long-run spread of (s, q), used by q0="settled"
  - failure_probability_curve(): P(t), showing that P(fail) depends on run length T
  - catalog_failure_probability(): P(fail) averaged over an FPI catalog
  - barrier_height()   : path-integral barrier, how close a slope sits to failure
  - threshold_from_fpi(): maps FPI (0-3) to failure thresholds
  - failure_statistics(): summary statistics from an ensemble run
  - threshold_from_vcd(): same mapping for 0-3 visual core description scores
  - run_sensitivity()  : one-at-a-time parameter sensitivity analysis

Physical parameter context (IODP Expeditions 343, 405, 386; defaults are C0019J):
  - Frontal prism Vp = 1550-1750 m/s, resistivity = 0.5-1.8 Ohm-m (Exp 405 LWD, Unit I)
  - Frontal prism porosity = 27-46%, Pc' = 17 MPa (JFAST Exp 343, Valdez et al. 2015)
  - Coseismic slip ~50 m at C0019 decollement, 2011 Tohoku-oki (Fulton et al. 2013)
  - Seismic strengthening of background hemipelagic sediment (Exp 386)

All functions use pure NumPy and require no JAX installation.
Vectorized ensemble simulation (N=10,000) runs in under one minute on CPU.
"""

import numpy as np


# =============================================================================
# PHYSICALLY CONSTRAINED DEFAULT PARAMETERS
# Informed by IODP Expeditions 343, 405, and 386 published proceedings.
# These are the base values used in run_ensemble() if none are supplied.
# =============================================================================

# Mainshock physical anchor:
# ~50 m of coseismic slip documented at the C0019 decollement
# during the 2011 Mw9 Tohoku-oki earthquake (Fulton et al. 2013;
# Chester et al. 2013, Science 342:1208-1211).
# SLIP_MAG = 3.0 is the dimensionless scaled equivalent used in simulation.
# Scaling factor: SLIP_MAG / SLIP_PHYSICAL_M = 3.0 / 50.0 = 0.06 per meter.
SLIP_PHYSICAL_M = 50.0   # meters, physical reference — do not use in simulation

# Slope noise physical context:
# sigma_q = 0.6 reflects weak, poorly consolidated frontal prism material.
# Supported by Vp = 1550-1750 m/s and resistivity = 0.5-1.8 Ohm-m
# in Logging Unit I at Site C0019 (Expedition 405 Scientists, 2025).

# Gamma (damping) physical context:
# gamma = 1.0 represents moderate restoring force.
# Higher values (1.5-2.0) are appropriate for seismically strengthened
# background hemipelagic sediment (Expedition 386; seismic strengthening
# effect documented in Japan Trench trench-fill basins).


# =============================================================================
# ENSEMBLE SIMULATION
# =============================================================================

def run_ensemble(
    N_paths     = 10_000,   # number of independent trajectories
    T           = 10.0,     # total simulation time (dimensionless units)
    dt          = 0.01,     # timestep
    gamma       = 1.0,      # slope damping coefficient (restoring force)
    sigma_q     = 0.6,      # slope noise amplitude; reflects weak prism material
    sigma_s     = 0.5,      # fault slip noise amplitude
    k_f         = 1.0,      # fault slip damping coefficient
    alpha       = 0.5,      # fault-to-slope coupling coefficient
    threshold   = 1.0,      # failure threshold for slope displacement
    slip_mag    = 3.0,      # mainshock slip magnitude (dimensionless scaled units)
    mainshock_t = 5.0,      # time at which mainshock impulse is applied
    seed        = 42,       # random seed for reproducibility
    q0          = 0.0,      # starting state: 0.0 (at rest), "settled", a number, or an array
    bridge      = False,    # Brownian-bridge correction for crossings between steps
):
    """
    Runs a vectorized ensemble of fault-coupled slope stability trajectories.

    Governing equations (Ornstein-Uhlenbeck processes):
      Fault slip:    ds = -k_f * s * dt + sigma_s * dW_s
      Slope:         dq = (-gamma * q + alpha * s) * dt + sigma_q * dW_q
      Mainshock:     s(t*) -> s(t*) + slip_mag  at t = mainshock_t

    Failure is defined as the first passage of q(t) above the threshold:
      tau = inf{ t > 0 : q(t) > threshold }

    All N_paths are simulated simultaneously using matrix operations,
    avoiding Python loops over paths for computational efficiency.

    Parameters
    ----------
    N_paths : int
        Number of independent trajectories in the ensemble.
    T : float
        Total simulation time (dimensionless units).
    dt : float
        Timestep.
    gamma : float
        Slope damping coefficient. Higher values reflect stronger
        restoring force (e.g., seismically strengthened sediment).
    sigma_q : float
        Slope noise amplitude. Reflects background tectonic variability;
        informed by low Vp (1550-1750 m/s) frontal prism material (Exp 405).
    sigma_s : float
        Fault slip noise amplitude.
    k_f : float
        Fault slip damping coefficient.
    alpha : float
        Fault-to-slope coupling coefficient. Controls how strongly
        fault slip drives slope displacement.
    threshold : float
        Failure threshold, normally threshold_from_fpi(FPI).
    slip_mag : float
        Mainshock slip magnitude in dimensionless scaled units.
        Physical anchor: ~50 m coseismic slip at C0019 (Fulton et al. 2013).
    mainshock_t : float
        Time at which the mainshock impulse is applied.
    seed : int
        Random seed for reproducibility.
    q0 : float, "settled", or array of shape (N_paths,)
        Where each path starts.
          0.0 (default) : every path at rest, s = q = 0.
          "settled"     : (s, q) drawn from the model's long-run spread,
                          stationary_covariance(). Removes the start-up
                          effect; recommended for new analyses.
          float         : every path starts at q = q0 (s = 0).
          array         : one starting q per path (s = 0).
        Starting values are drawn AFTER the noise arrays, so changing q0
        never changes the random kicks for a given seed.
    bridge : bool
        False (default) checks failure only at the time steps, which misses
        excursions above threshold between steps and biases p_fail low by a
        dt-dependent amount. True adds the Brownian-bridge probability of an
        unobserved crossing, exp(-2 (theta - q_t)(theta - q_t+1) /
        (sigma_q^2 dt)), so p_fail converges as dt shrinks.

    Returns
    -------
    q_ensemble : np.ndarray, shape (T_steps+1, N_paths)
        Slope displacement at every timestep for every path.
    s_ensemble : np.ndarray, shape (T_steps+1, N_paths)
        Fault slip at every timestep for every path.
    p_fail : float
        Fraction of paths where slope exceeded threshold at any point.
    transported : np.ndarray, shape (N_paths,)
        Time-integrated transported sediment for each path.
        Computed as sum of max(q - threshold, 0) * dt.
        Captures both exceedance duration and magnitude.
    """
    rng            = np.random.default_rng(seed)   # reproducible random number generator
    steps          = int(T / dt)                    # total number of timesteps
    mainshock_step = int(mainshock_t / dt)          # timestep index of mainshock

    # Pre-generate all noise at once — faster than per-step generation
    noise_q = rng.standard_normal((steps, N_paths))   # slope noise array
    noise_s = rng.standard_normal((steps, N_paths))   # fault noise array

    # Initialize storage arrays for full trajectories
    q_ensemble = np.zeros((steps + 1, N_paths))   # slope displacement
    s_ensemble = np.zeros((steps + 1, N_paths))   # fault slip

    # Starting state. It is drawn after the noise arrays, so for a given seed
    # changing q0 changes where paths start but never the random kicks.
    if isinstance(q0, str):
        if q0 != "settled":
            raise ValueError('q0 must be a number, an array, or "settled"')
        # "settled": draw (s, q) from the model's long-run (stationary) spread
        cov = stationary_covariance(gamma, k_f, alpha, sigma_q, sigma_s)
        start = rng.multivariate_normal([0.0, 0.0], cov, size=N_paths)
        s_ensemble[0], q_ensemble[0] = start[:, 0], start[:, 1]
    else:
        # A single value or one value per path; fault slip starts at rest
        q_ensemble[0] = np.broadcast_to(np.asarray(q0, dtype=float), (N_paths,))

    # Forward integration — time loop only, paths are vectorized
    for t in range(steps):

        q = q_ensemble[t]   # current slope displacement, all paths
        s = s_ensemble[t]   # current fault slip, all paths

        # Apply mainshock impulse to all paths simultaneously at designated step
        if t == mainshock_step:
            s = s + slip_mag   # additive impulse
            s_ensemble[t] = s  # record the impulse so s(t) plots show the jump

        # Fault slip OU step — vectorized across all N_paths
        s_new = s + (-k_f * s * dt) + sigma_s * np.sqrt(dt) * noise_s[t]

        # Slope OU step with fault coupling term — vectorized across all N_paths
        q_new = q + (-gamma * q + alpha * s) * dt + sigma_q * np.sqrt(dt) * noise_q[t]

        # Store updated states
        q_ensemble[t + 1] = q_new
        s_ensemble[t + 1] = s_new

    # Compute failure statistics across full ensemble
    exceeded     = (q_ensemble > threshold)    # boolean array, True where failure occurs
    any_exceeded = exceeded.any(axis=0)        # True for each path that ever failed
    p_fail       = any_exceeded.mean()         # fraction of paths that failed
    # Optional correction for crossings that happen between time steps
    if bridge and sigma_q > 0:
        p_fail = _bridge_p_fail(q_ensemble, threshold, sigma_q, dt, any_exceeded)

    # Time-integrated transport: captures both crossing frequency and exceedance magnitude
    # Physical interpretation: proxy for total remobilized sediment volume
    exceedance  = np.maximum(q_ensemble - threshold, 0.0)   # only positive exceedances
    transported = exceedance.sum(axis=0) * dt               # integrate over time

    return q_ensemble, s_ensemble, p_fail, transported


def _bridge_p_fail(q_ensemble, threshold, sigma_q, dt, any_exceeded):
    """
    Failure probability including crossings between time steps.

    Between two steps that are both below the threshold, a Brownian path
    still crosses with probability exp(-2 g0 g1 / (sigma_q^2 dt)), where g0
    and g1 are the distances below the threshold at the two steps. A path's
    probability of surviving is the product over steps of (1 - that
    probability); paths that crossed at a step have failed outright.
    """
    # Distance below the threshold at the start and end of every step
    gap0 = threshold - q_ensemble[:-1]
    gap1 = threshold - q_ensemble[1:]

    # Bridge crossing probability, only for steps that stay below threshold
    below  = (gap0 > 0) & (gap1 > 0)
    p_step = np.where(below, np.exp(-2.0 * gap0 * gap1 / (sigma_q ** 2 * dt)), 0.0)

    # Survival probability per path, summed in log space for numerical stability
    log_survive = np.log1p(-np.clip(p_step, 0.0, 1.0 - 1e-15)).sum(axis=0)

    # Paths that crossed at a step failed; others fail with 1 - survival
    p_path = np.where(any_exceeded, 1.0, -np.expm1(log_survive))
    return float(p_path.mean())


def stationary_covariance(gamma, k_f, alpha, sigma_q, sigma_s):
    """
    Long-run covariance of (s, q) for the coupled OU system.

    Solves the Lyapunov equation A S + S A^T + Q = 0 with
    A = [[-k_f, 0], [alpha, -gamma]] and Q = diag(sigma_s^2, sigma_q^2).
    Returns a 2x2 array ordered (s, q).
    """
    # Variance of fault slip: an uncoupled OU process
    ss = sigma_s ** 2 / (2.0 * k_f)

    # Covariance of slip and slope, set by the coupling alpha
    sq = alpha * ss / (gamma + k_f)

    # Variance of slope displacement: own noise plus what coupling transfers from s
    qq = (sigma_q ** 2 + 2.0 * alpha * sq) / (2.0 * gamma)

    return np.array([[ss, sq], [sq, qq]])


def failure_probability_curve(q_ensemble, threshold):
    """
    Cumulative failure probability P(t): the fraction of paths that have
    exceeded the threshold at or before each step.

    P(fail) from run_ensemble() is the last value of this curve, so it
    depends on the run length T. Report T (in relaxation times 1/gamma) or
    the full curve.

    Returns
    -------
    np.ndarray, shape (T_steps+1,)
    """
    # A path stays "failed" once it has crossed: running maximum over time,
    # then the fraction of failed paths at each step
    return np.maximum.accumulate(q_ensemble > threshold, axis=0).mean(axis=1)


def catalog_failure_probability(fpi_values, alpha=0.5, N_paths=5000, **params):
    """
    Failure probability averaged over an FPI catalog instead of one fixed
    threshold.

    One ensemble is run (the paths do not depend on the threshold); each
    record's FPI sets its threshold through threshold_from_fpi(), and P is
    the mean over records. NaN FPI values (drilling artifacts) are dropped.

    Parameters
    ----------
    fpi_values : array-like
        FPI score of each catalog record.
    alpha : float
        Fault-to-slope coupling coefficient.
    N_paths : int
        Ensemble size.
    **params
        Other run_ensemble() arguments (gamma, sigma_q, T, ...). A
        "threshold" entry is ignored.

    Returns
    -------
    dict with keys:
        p_fail    : float  catalog-weighted mean failure probability
        by_fpi    : dict   {FPI value: failure probability}
        n_records : int    records used
    """
    # Keep records that have an FPI score
    f = np.asarray(fpi_values, dtype=float)
    f = f[~np.isnan(f)]
    if f.size == 0:
        raise ValueError("no FPI values to average over")

    # One ensemble with no failure threshold; thresholds are applied below
    params = {k: v for k, v in params.items() if k != "threshold"}
    q, _, _, _ = run_ensemble(N_paths=N_paths, alpha=alpha, threshold=np.inf, **params)

    # Failure probability at each distinct FPI value present in the catalog
    by = {float(v): float((q > threshold_from_fpi(v)).any(axis=0).mean())
          for v in np.unique(f)}

    # Weight by how often each FPI value occurs
    p = float(np.mean([by[float(v)] for v in f]))
    return dict(p_fail=p, by_fpi=by, n_records=int(f.size))


# =============================================================================
# LYAPUNOV EXPONENT
# =============================================================================

def ensemble_spread_growth(q_ensemble, dt, warmup_fraction=0.01):
    """
    Mean log-growth rate of the ensemble's spread about its mean.

    Every path in a run_ensemble() output receives independent noise, so the
    spread grows because noise accumulates, starting from zero (all paths
    begin at the same state) and leveling off at the stationary width
    sigma_q / sqrt(2 gamma). The value returned measures how fast the
    ensemble fills that width over the window. It is positive for any
    parameters, does not use the failure threshold, and is not a measure of
    sensitivity to initial conditions: use finite_time_lyapunov() for that
    and barrier_height() for distance to failure.

    Method:
      1. Compute the ensemble mean trajectory as the reference.
      2. Measure each path's deviation from the reference at every timestep.
      3. Average the per-step change in log deviation across paths.
      4. Exclude a warmup window and divide by dt to get units of 1/time.

    Parameters
    ----------
    q_ensemble : np.ndarray, shape (T_steps, N_paths)
        Slope displacement ensemble from run_ensemble().
    dt : float
        Simulation timestep.
    warmup_fraction : float
        Fraction of total timesteps excluded at the start, where deviations
        are at the numerical floor and log-growth is not meaningful.
        Default 0.01 (100 steps for T=10, dt=0.01).

    Returns
    -------
    rate : float
        Ensemble spread growth rate, 1/time.
    log_growth : np.ndarray, shape (T_steps-1,)
        Mean log-growth rate at each timestep.
    """
    # Ensemble mean trajectory at each timestep: the reference trajectory
    reference = q_ensemble.mean(axis=1, keepdims=True)   # shape: (T_steps, 1)

    # Deviation of each path from the ensemble mean
    delta = q_ensemble - reference                        # shape: (T_steps, N_paths)

    # Log magnitude of deviation; the epsilon floor prevents log(0) at t = 0
    log_delta = np.log(np.abs(delta) + 1e-10)

    # Mean log-growth rate per timestep, averaged over all paths
    log_growth = np.diff(log_delta, axis=0).mean(axis=1)  # shape: (T_steps-1,)

    # Exclude the start-up window, then average and convert to 1/time
    warmup = max(1, int(warmup_fraction * len(log_growth)))
    rate   = log_growth[warmup:].mean() / dt

    return rate, log_growth


def calculate_lyapunov(q_ensemble, dt, warmup_fraction=0.01):
    """
    Deprecated name for ensemble_spread_growth(), kept for API compatibility.

    The value is the ensemble spread growth rate, not a Lyapunov exponent.
    Use ensemble_spread_growth() for this quantity and finite_time_lyapunov()
    for the Lyapunov exponent.
    """
    import warnings
    warnings.warn("calculate_lyapunov() returns the ensemble spread growth rate, not a "
                  "Lyapunov exponent. Use ensemble_spread_growth() for this quantity "
                  "and finite_time_lyapunov() for the exponent.", DeprecationWarning,
                  stacklevel=2)
    return ensemble_spread_growth(q_ensemble, dt, warmup_fraction)


def finite_time_lyapunov(gamma=1.0, k_f=1.0, alpha=0.5, sigma_q=0.6, sigma_s=0.5,
                         dt=0.01, slip_mag=3.0, mainshock_t=5.0, T_lyap=200.0,
                         eps=1e-6, N_paths=50, seed=42, **_ignored):
    """
    Maximal Lyapunov exponent by the renormalized twin-trajectory
    (Benettin) method.

    Each reference path has a twin started eps away in both q and s and
    driven by the same noise. After every step the separation is measured,
    its log-growth accumulated, and the twin reset to distance eps along the
    current separation direction. The mean accumulated log-growth divided by
    T_lyap is the exponent. T_lyap is long (default 200) because when
    gamma == k_f the finite-time rate converges only like ln(t)/t.

    For this linear system the exact answer is the largest eigenvalue of
    [[-gamma, alpha], [0, -k_f]], i.e. max(-gamma, -k_f); both are returned
    so the numerical estimate can be checked.

    Extra keyword arguments (e.g. a run_ensemble parameter dict) are ignored.

    Returns
    -------
    dict with keys:
        numeric  : float  estimated exponent, 1/time
        analytic : float  exact value max(-gamma, -k_f)
        chaotic  : bool   True if the estimate is positive
    """
    rng   = np.random.default_rng(seed)
    steps = int(T_lyap / dt)              # integration steps over the window
    ms    = int(mainshock_t / dt)         # step at which the mainshock is applied

    # Reference paths start at rest; twins start eps away, split between q and s
    q  = np.zeros(N_paths)
    s  = np.zeros(N_paths)
    dq = np.full(N_paths, eps / np.sqrt(2))
    ds = dq.copy()
    log_sum = np.zeros(N_paths)           # accumulated log-growth of the separation

    for t in range(steps):
        # One set of noise increments, shared by each reference path and its twin
        dWq = rng.standard_normal(N_paths) * np.sqrt(dt)
        dWs = rng.standard_normal(N_paths) * np.sqrt(dt)

        # Mainshock impulse to fault slip (the twin is offset from s, so it gets it too)
        if t == ms:
            s = s + slip_mag

        # Twin state = reference + current separation
        q2, s2 = q + dq, s + ds

        # Advance reference and twin with the same Euler-Maruyama step
        q,  s  = (q  + (-gamma * q  + alpha * s ) * dt + sigma_q * dWq,
                  s  + (-k_f * s ) * dt + sigma_s * dWs)
        q2, s2 = (q2 + (-gamma * q2 + alpha * s2) * dt + sigma_q * dWq,
                  s2 + (-k_f * s2) * dt + sigma_s * dWs)

        # Measure the new separation and accumulate its log-growth
        dq, ds = q2 - q, s2 - s
        d = np.hypot(dq, ds)
        log_sum += np.log(d / eps)

        # Renormalize the separation back to length eps, keeping its direction
        dq, ds = dq * eps / d, ds * eps / d

    numeric  = float(np.mean(log_sum) / T_lyap)
    analytic = float(max(-gamma, -k_f))
    return dict(numeric=numeric, analytic=analytic, chaotic=numeric > 0)


def barrier_height(threshold, gamma, sigma_q, mean=0.0):
    """
    Onsager-Machlup / Freidlin-Wentzell barrier for an OU slope to reach the
    failure threshold:  B = gamma * (threshold - mean)^2 / sigma_q^2.

    The rate of noise-driven failure scales as exp(-B), so a smaller B means
    the slope sits closer to failure. Unlike P(fail), B does not depend on
    the simulation length T, which makes it the better quantity for
    comparing how near-critical different sites are.

    Parameters
    ----------
    threshold : float or array
        Failure threshold theta (e.g. from threshold_from_fpi()).
    gamma : float
        Slope damping (restoring force).
    sigma_q : float
        Slope noise amplitude.
    mean : float
        Long-run mean of q (0 for the slope-only model).

    Returns
    -------
    float or np.ndarray
        Barrier height B (dimensionless).
    """
    # Squared distance from the long-run mean to the threshold, scaled by the
    # restoring force and divided by the noise variance
    return gamma * (np.asarray(threshold, dtype=float) - mean) ** 2 / sigma_q ** 2


# =============================================================================
# FAILURE STATISTICS
# =============================================================================

def failure_statistics(q_ensemble, transported, threshold, dt):
    """
    Computes summary statistics from a completed ensemble run.

    Parameters
    ----------
    q_ensemble : np.ndarray, shape (T_steps, N_paths)
        Slope displacement ensemble from run_ensemble().
    transported : np.ndarray, shape (N_paths,)
        Time-integrated transported sediment from run_ensemble().
    threshold : float
        Failure threshold used in the simulation.
    dt : float
        Simulation timestep.

    Returns
    -------
    dict with keys:
        p_fail              : float   fraction of paths that failed
        mean_transport      : float   mean transported sediment across paths
        std_transport       : float   standard deviation of transported sediment
        median_transport    : float   median transported sediment
        max_q               : float   maximum slope displacement across ensemble
        n_paths             : int     number of paths in ensemble
        power_law_exponent  : float   exponent of power-law fit to transport distribution
        power_law_r2        : float   R-squared of power-law fit
    """
    # Failure fraction — paths that exceeded threshold at any timestep
    exceeded = (q_ensemble > threshold).any(axis=0)
    p_fail   = exceeded.mean()

    # Power-law fit to transported sediment distribution
    # Natural landslide volume distributions commonly follow power laws
    # (e.g., Malamud et al. 2004); fitting here tests whether model output
    # is consistent with observed submarine landslide scaling relationships
    nonzero = transported[transported > 0]   # exclude zero-transport paths

    if len(nonzero) > 10:
        log_m             = np.log10(nonzero)
        counts, edges     = np.histogram(log_m, bins=20)
        midpoints         = (edges[:-1] + edges[1:]) / 2
        valid             = counts > 0   # exclude empty bins from fit

        if valid.sum() > 3:
            # Fit log-log linear model: log10(count) ~ a * log10(mass) + b
            coeffs    = np.polyfit(midpoints[valid], np.log10(counts[valid]), 1)
            residuals = np.log10(counts[valid]) - np.polyval(coeffs, midpoints[valid])
            ss_res    = (residuals ** 2).sum()
            ss_tot    = ((np.log10(counts[valid]) - np.log10(counts[valid]).mean()) ** 2).sum()
            r_sq      = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            power_law_fit = (coeffs[0], r_sq)
        else:
            power_law_fit = (np.nan, np.nan)   # insufficient bins for reliable fit
    else:
        power_law_fit = (np.nan, np.nan)       # insufficient nonzero paths

    return {
        'p_fail'            : float(p_fail),
        'mean_transport'    : float(transported.mean()),
        'std_transport'     : float(transported.std()),
        'median_transport'  : float(np.median(transported)),
        'max_q'             : float(q_ensemble.max()),
        'n_paths'           : q_ensemble.shape[1],
        'power_law_exponent': power_law_fit[0],
        'power_law_r2'      : power_law_fit[1],
    }


# =============================================================================
# VCD-TO-THRESHOLD MAPPING
# =============================================================================

def threshold_from_vcd(stability_score):
    """
    Maps a VCD stability score (0-3) to a failure threshold for the slope model.

    The mapping is physically motivated by the mechanical contrast between
    fabric classes observed in IODP core material:
      Score 3 (intact bedding)  -> high threshold (theta = 2.00): stable slope
      Score 2 (coherent block)  -> moderate threshold (theta = 1.33)
      Score 1 (scaly fabric)    -> low threshold (theta = 0.67): near-failure
      Score 0 (slurried / MTD)  -> threshold = 0: failure already occurred

    The linear mapping (theta = score * 2/3) is the maximum-entropy choice
    given only the constraint that threshold increases monotonically with
    stability score. A nonlinear mapping would require additional mechanical
    justification not currently available from the core data.

    The threshold range [0, 2] puts score 3 at 2 / sigma_q = 3.3 sigma_q
    for sigma_q = 0.6. In units of the slope's long-run spread,
    sigma_q / sqrt(2 gamma) = 0.42 at C0019J, that is about 4.7 standard
    deviations.

    Parameters
    ----------
    stability_score : float or np.ndarray
        VCD stability score(s) in range [0, 3].

    Returns
    -------
    threshold : float or np.ndarray
        Failure threshold(s) for use in run_ensemble().
    """
    # Linear scaling: score 3 -> 2.0, score 0 -> 0.0
    # Clamp to [0, 2] to prevent negative thresholds from out-of-range scores
    threshold = np.clip(
        np.asarray(stability_score, dtype=float) * (2.0 / 3.0),
        0.0,
        2.0
    )
    return threshold


def threshold_from_fpi(fpi):
    """
    Map Fabric Preservation Index (0-3) to the failure threshold.
    theta = FPI * 2/3, clipped to [0, 2]. Same mapping as threshold_from_vcd,
    named for the two-axis FPI catalog. Returns a float for scalar input.
    """
    th = np.clip(np.asarray(fpi, dtype=float) * (2.0 / 3.0), 0.0, 2.0)
    return float(th) if th.ndim == 0 else th


# =============================================================================
# SENSITIVITY ANALYSIS
# =============================================================================

def run_sensitivity(param_grid, base_params, N_paths=5000):
    """
    Runs a one-at-a-time parameter sensitivity analysis.

    Each parameter in param_grid is varied across its specified values
    while all other parameters are held at their base values. This tests
    whether the qualitative result (fault coupling increases failure
    probability) is robust across physically plausible parameter ranges.

    Physical parameter ranges are informed by IODP Expeditions 343, 405, 386:
      alpha     : 0.2-0.9   (uncertainty in coseismic stress transfer efficiency)
      sigma_q   : 0.3-1.0   (range from seismically strengthened to weak remobilized)
      slip_mag  : 1.0-5.0   (scaled from ~50 m physical coseismic slip)
      gamma     : 0.5-2.0   (range from weak to seismically strengthened sediment)
      threshold : 0.33-2.0  (spans VCD scores 0 through 3 via threshold_from_vcd)

    Parameters
    ----------
    param_grid : dict
        Keys are parameter names matching run_ensemble() kwargs.
        Values are lists of values to test for that parameter.
    base_params : dict
        Base parameter values for all run_ensemble() kwargs.
        All parameters not being varied are held at these values.
    N_paths : int
        Ensemble size per run. Smaller than production for speed;
        5000 gives stable statistics for sensitivity comparisons.

    Returns
    -------
    pd.DataFrame with columns:
        parameter      : str    name of the varied parameter
        value          : float  value tested
        p_fail         : float  failure probability at that value
        mean_transport : float  mean transported sediment at that value
    """
    import pandas as pd

    results = []   # accumulate results across all parameter-value combinations
    total   = sum(len(v) for v in param_grid.values())   # total runs for progress reporting
    done    = 0

    for param_name, values in param_grid.items():
        for val in values:
            # Build parameter set: base values with one parameter overridden
            params              = base_params.copy()
            params[param_name]  = val
            params['N_paths']   = N_paths

            # Run ensemble and extract summary statistics
            _, _, p_fail, transported = run_ensemble(**params)

            results.append({
                'parameter'     : param_name,
                'value'         : val,
                'p_fail'        : round(float(p_fail), 4),
                'mean_transport': round(float(transported.mean()), 4),
            })

            done += 1
            print(f"  [{done}/{total}] {param_name} = {val:.3f}  ->  p_fail = {p_fail:.3f}")

    return pd.DataFrame(results)
