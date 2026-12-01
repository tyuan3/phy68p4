import numpy as np
import matplotlib.pyplot as plt

# Constants from Table 1 & Eq. (2)
DAYS_PER_YEAR = 365.25
M_JUP_IN_EARTH = 317.83  # For the Jupiter benchmark check


# =====================================================================
# Task A.1: Forward Model
# =====================================================================
def forward_model(planets, m_star, times):
    """
    Compute the star's line-of-sight radial velocity from Eq. (1) and Eq. (2).

    Parameters
    ----------
    planets : list of tuples or dicts
        Each planet specified as (period_days, m_sin_i_earth, phase_rad)
        or {"period": ..., "m_sin_i": ..., "phase": ...}.
    m_star : float
        Stellar mass in Solar masses (M_sun).
    times : array_like
        Observation timestamps in days.

    Returns
    -------
    rv : np.ndarray
        Total radial velocity of the star at each timestamp in m/s.
    """
    times = np.asarray(times, dtype=float)
    rv = np.zeros_like(times)

    for planet in planets:
        if isinstance(planet, dict):
            period = planet["period"]
            m_sin_i = planet["m_sin_i"]
            phase = planet["phase"]
        else:
            period, m_sin_i, phase = planet

        # Eq. (2): Velocity semi-amplitude K in m/s
        period_yr = period / DAYS_PER_YEAR
        k_amp = (
            0.0895
            * m_sin_i
            * (period_yr ** (-1.0 / 3.0))
            * (m_star ** (-2.0 / 3.0))
        )

        # Eq. (1): Cosine convention
        rv += k_amp * np.cos((2.0 * np.pi * times / period) + phase)

    return rv


# =====================================================================
# Task A.2: Observing Schedule & Synthetic Data Generator
# =====================================================================
def simulate_observations(
    planets, m_star, sigma=2.5, season_length=120, jitter_hours=1.0, seed=42
):
    """
    Generate one observing season of weeknight measurements with timing jitter
    and Gaussian velocity noise.

    Parameters
    ----------
    planets : list of tuples or dicts
        Planet parameters (period_days, m_sin_i_earth, phase_rad).
    m_star : float
        Stellar mass in Solar masses (M_sun).
    sigma : float, optional
        Gaussian velocity noise standard deviation in m/s (Table 1 default: 2.5).
    season_length : int, optional
        Total length of observing season in days (Table 1 default: 120).
    jitter_hours : float, optional
        Maximum timing jitter in hours, +/- jitter_hours (Table 1 default: 1.0).
    seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    t_obs : np.ndarray
        Observation timestamps in days (N = 86 for 120 days).
    v_obs : np.ndarray
        Simulated noisy radial velocities in m/s.
    sigma_arr : np.ndarray
        Array of measurement uncertainties (constant sigma) in m/s.
    """
    rng = np.random.default_rng(seed)

    # 1. Generate weeknight timestamps (skip weekend days 5 and 6 of each 7-day week)
    all_days = np.arange(season_length)
    weeknights = all_days[(all_days % 7) < 5].astype(float)

    # 2. Add timing jitter (+/- 1 hour converted to days)
    jitter_days = jitter_hours / 24.0
    t_obs = weeknights + rng.uniform(-jitter_days, jitter_days, size=len(weeknights))

    # 3. Evaluate the forward model at those exact observing times
    v_true = forward_model(planets, m_star, t_obs)

    # 4. Add Gaussian measurement noise
    v_obs = v_true + rng.normal(0.0, sigma, size=len(t_obs))
    sigma_arr = np.full_like(t_obs, sigma)

    return t_obs, v_obs, sigma_arr


# =====================================================================
# Verification & Task A.3 Exploration Plots
# =====================================================================
if __name__ == "__main__":
    # --- 1. Benchmark check (Jupiter & Earth around 1.0 M_sun) ---
    m_sun = 1.0
    jup_period = 11.862 * DAYS_PER_YEAR
    k_jup = np.max(
        forward_model([(jup_period, M_JUP_IN_EARTH, 0.0)], m_sun, np.linspace(0, jup_period, 5000))
    )
    k_earth = np.max(
        forward_model([(DAYS_PER_YEAR, 1.0, 0.0)], m_sun, np.linspace(0, DAYS_PER_YEAR, 5000))
    )
    print(f"Benchmark Check -> Jupiter K = {k_jup:.2f} m/s (~12.5), Earth K = {k_earth:.4f} m/s (~0.09)")

    # --- 2. Define 1-, 2-, and 3-planet systems using Table 1 & Fig. 2 values ---
    # 1-planet system matches Figure 2: P = 9.4 d, m*sin(i) = 20 M_Earth
    sys_1 = [(9.4, 20.0, 0.0)]
    sys_2 = [(9.4, 20.0, 0.0), (24.5, 25.0, 1.2)]
    sys_3 = [(9.4, 20.0, 0.0), (24.5, 25.0, 1.2), (43.0, 30.0, 2.5)]

    systems = [
        ("1 Planet (Fig. 2 parameters: P=9.4d, M=20 M_Earth)", sys_1),
        ("2 Planets (P=9.4d, 24.5d)", sys_2),
        ("3 Planets (P=9.4d, 24.5d, 43.0d)", sys_3),
    ]

    t_smooth = np.linspace(0, 120, 1500)

    # --- 3. Plot time series for 1-, 2-, and 3-planet systems ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, (title, planets) in zip(axes, systems):
        v_smooth = forward_model(planets, m_sun, t_smooth)
        t_obs, v_obs, err = simulate_observations(planets, m_sun, sigma=2.5, seed=42)

        ax.plot(t_smooth, v_smooth, color="tab:blue", label="True forward model")
        ax.errorbar(
            t_obs, v_obs, yerr=err, fmt="o", color="black",
            markersize=4, elinewidth=1, alpha=0.8, label=f"Simulated data (N={len(t_obs)})"
        )
        ax.set_ylabel("RV [m/s]")
        ax.set_title(title)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time [days]")
    plt.tight_layout()
    plt.show()

    # --- 4. Phase-folded plot for the 1-planet system ---
    p_true = sys_1[0][0]
    t_obs, v_obs, err = simulate_observations(sys_1, m_sun, sigma=2.5, seed=42)

    # Fold times modulo the true period (normalized to orbital phase in [0, 1])
    phase_obs = (t_obs % p_true) / p_true
    phase_smooth = np.linspace(0, 1, 500)
    v_phase_smooth = forward_model(sys_1, m_sun, phase_smooth * p_true)

    plt.figure(figsize=(8, 4))
    plt.plot(phase_smooth, v_phase_smooth, color="tab:blue", label="True model")
    plt.errorbar(
        phase_obs, v_obs, yerr=err, fmt="o", color="black",
        markersize=5, elinewidth=1, alpha=0.8, label="Phase-folded observations"
    )
    plt.xlabel(f"Orbital Phase (t mod {p_true} d) / P")
    plt.ylabel("Radial Velocity [m/s]")
    plt.title("Single-Planet System Folded on True Period")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()