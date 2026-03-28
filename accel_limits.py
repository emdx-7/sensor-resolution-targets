"""
accel_limits.py

Compute the maximum lateral and longitudinal acceleration bounds independently
by combining the weight transfer model from corner_weights.py with nonlinear
tyre friction curves (mu vs Fz, separate for lateral and longitudinal).

Lateral and longitudinal limits are treated as fully independent — no combined
friction circle coupling.

Longitudinal mu(Fz) curves are derived from Hoosier 18.0x6.0-10 R20 Calspan
TTC data (run B2356run72), 12 psi, SA=0, IA=0, 0.6 Fx scale factor removed.
Lateral mu(Fz) curve is a placeholder — replace with real tyre data when available.
"""

import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from corner_weights import Car, calc_corner_weights, nominal_car, loads_car


# ── Friction scaling factors ─────────────────────────────────────────────────
# Applied to mu(Fz) before computing friction capacity. Tune as needed.

MU_SCALE_LAT   = 0.6   # placeholder — update when real lateral data available
MU_SCALE_ACCEL = 0.6   # Hoosier R20 longitudinal accel (unscaled raw data)
MU_SCALE_BRAKE = 0.6   # Hoosier R20 longitudinal brake (unscaled raw data)


# ── Tyre mu(Fz) curves ───────────────────────────────────────────────────────

def _fit_poly(fz_pts, mu_pts, deg=3):
    """Fit a polynomial and return a callable mu(Fz)."""
    coeffs = np.polyfit(fz_pts, mu_pts, deg)
    poly = np.poly1d(coeffs)
    def mu_fn(fz):
        fz = np.asarray(fz, dtype=float)
        return np.clip(poly(fz), 0.0, None)
    return mu_fn


def _make_mu_lat_curve():
    """
    Lateral mu(Fz) curve from Hoosier 18.0x6.0-10 R20, Calspan TTC run B2356run4,
    ~10 psi, SR=0, IA=0. Peak mu per nominal Fz bin + extrapolated point at 2000 N.
    Deg-3 polynomial fit. 0.6 Fy scale already applied. Arrays from wip_fy.py output.
    """
    fz_pts = np.array([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000])
    mu_pts = np.array([1.66, 1.65, 1.6402, 1.5875, 1.5534, 1.5327, 1.52, 1.5101, 1.4975, 1.477, 1.4433, 1.391, 1.3149, 1.2096, 1.0699, 0.8903])  # paste wip_fy output here
    mu_pts /= 0.6
    return _fit_poly(fz_pts, mu_pts, deg=3)


def _make_mu_lon_accel_curve():
    """
    Longitudinal mu(Fz) for acceleration (drive traction).
    Hoosier 18.0x6.0-10 R20, Calspan TTC run B2356run72, 12 psi, SA=0, IA=0.
    Data points: peak Fx values read from wip_fx, 0.6 scale factor removed.
    mu = Fx_unscaled / Fz  where Fx_unscaled = Fx_scaled / 0.6
    """
    fz_pts = np.array([2, 200.0, 665.0, 900.0, 1120.0])
    fx_pts = np.array([2.81, 281, 950, 1260, 1560]) / 0.6 #unscaled from import
    mu_pts = fx_pts / fz_pts
    return _fit_poly(fz_pts, mu_pts, deg=2)


def _make_mu_lon_brake_curve():
    """
    Longitudinal mu(Fz) for braking.
    Hoosier 18.0x6.0-10 R20, Calspan TTC run B2356run72, 12 psi, SA=0, IA=0.
    Data points: peak Fx values read from wip_fx, 0.6 scale factor removed.
    mu = |Fx_unscaled| / Fz  where Fx_unscaled = Fx_scaled / 0.6
    """
    fz_pts = np.array([2, 200.0, 640.0, 860.0, 1070.0])
    fx_pts = np.array([-2.88, -288, -989, -1330,-1650]) / 0.6 #unscaled from import
    mu_pts = np.abs(fx_pts / fz_pts)
    return _fit_poly(fz_pts, mu_pts, deg=2)


mu_lat   = _make_mu_lat_curve()
mu_accel = _make_mu_lon_accel_curve()
mu_brake = _make_mu_lon_brake_curve()


# ── Tyre friction capacity helpers ──────────────────────────────────────────

def _total_lat_capacity(corners: dict) -> float:
    """Sum of MU_SCALE_LAT * mu_lat(Fz) * Fz across all four tyres [N]."""
    total = 0.0
    for fz in corners.values():
        fz = max(fz, 0.0)
        total += MU_SCALE_LAT * mu_lat(fz) * fz
    return total


def _total_lon_capacity(corners: dict, mu_fn, scale: float) -> float:
    """Sum of scale * mu_fn(Fz) * Fz across the given tyres [N]."""
    total = 0.0
    for fz in corners.values():
        fz = max(fz, 0.0)
        total += scale * mu_fn(fz) * fz
    return total


# ── Core iterative solvers ───────────────────────────────────────────────────

def find_max_lateral(car: Car, velocity: float) -> float:
    """
    Find the maximum pure lateral acceleration [g] at a given velocity.

    Solved iteratively: as ay increases, load transfers laterally, changing
    each tyre's Fz and therefore its friction capacity. The limit is where
    total lateral capacity across all four tyres equals the required lateral
    force (total_mass * ay * g).

    No longitudinal acceleration is assumed (ax = 0).
    """
    g = 9.81
    total_mass = car.car_mass + car.driver_mass

    def residual(ay_g):
        corners = calc_corner_weights(car, velocity, ax_g=0.0, ay_g=ay_g)
        capacity = _total_lat_capacity(corners)
        required = total_mass * ay_g * g
        return capacity - required

    try:
        ay_max = brentq(residual, 0.01, 10.0, xtol=1e-4)
    except ValueError:
        ay_max = np.nan
    return ay_max


def find_max_longitudinal(car: Car, velocity: float,
                           direction: str = "brake") -> float:
    """
    Find the maximum pure longitudinal acceleration [g] at a given velocity.

    direction: "brake"  -> positive ax (load transfers forward)
               "accel"  -> negative ax (load transfers rearward)

    No lateral acceleration is assumed (ay = 0).
    """
    g = 9.81
    total_mass = car.car_mass + car.driver_mass
    sign = +1.0 if direction == "brake" else -1.0

    def residual(ax_mag):
        corners = calc_corner_weights(car, velocity, ax_g=sign * ax_mag, ay_g=0.0)
        if direction == "accel":
            # Rear-wheel drive: only rear tyres generate traction
            driven = {c: corners[c] for c in ("RL", "RR")}
            capacity = _total_lon_capacity(driven, mu_accel, MU_SCALE_ACCEL)
        else:
            capacity = _total_lon_capacity(corners, mu_brake, MU_SCALE_BRAKE)
        required = total_mass * ax_mag * g
        return capacity - required

    try:
        ax_max = brentq(residual, 0.01, 10.0, xtol=1e-4)
    except ValueError:
        ax_max = np.nan
    return ax_max


# ── Sweep functions ──────────────────────────────────────────────────────────

def sweep_limits_vs_velocity(car: Car, velocities: np.ndarray) -> dict:
    """
    Sweep velocity and return pure lateral and longitudinal bounds at each speed.

    Returns dict with keys:
        "ay"      : max lateral [g]
        "ax_brake": max braking [g]  (positive)
        "ax_accel": max acceleration [g]  (magnitude, positive)
    """
    return {
        "ay":       np.array([find_max_lateral(car, v) for v in velocities]),
        "ax_brake": np.array([find_max_longitudinal(car, v, "brake") for v in velocities]),
        "ax_accel": np.array([find_max_longitudinal(car, v, "accel") for v in velocities]),
    }


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_mu_curves(fz_range: np.ndarray = None):
    """Plot mu(Fz) curves for lateral (placeholder), accel, and brake."""
    if fz_range is None:
        fz_range = np.linspace(100, 3000, 300)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fz_range, MU_SCALE_LAT   * mu_lat(fz_range),   label="lateral μ(Fz)  [placeholder]")
    ax.plot(fz_range, MU_SCALE_ACCEL * mu_accel(fz_range), label="lon accel μ(Fz)", linestyle="--")
    ax.plot(fz_range, MU_SCALE_BRAKE * mu_brake(fz_range), label="lon brake μ(Fz)", linestyle=":")
    ax.set_xlabel("Fz (N)")
    ax.set_ylabel("μ  (–)")
    ax.set_title("Tyre friction coefficient vs normal load")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    return fig


def plot_limits_vs_velocity(car: Car, velocities: np.ndarray, label: str = "car"):
    """Plot pure lateral and longitudinal acceleration limits vs velocity."""
    limits = sweep_limits_vs_velocity(car, velocities)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Friction-limited acceleration bounds vs velocity  [{label}]",
                 fontsize=12, fontweight="bold")

    axes[0].plot(velocities, limits["ay"])
    axes[1].plot(velocities, limits["ax_brake"], label="brake")
    axes[1].plot(velocities, limits["ax_accel"], label="accel", linestyle="--")

    axes[0].set_xlabel("Velocity (m/s)")
    axes[0].set_ylabel("Max ay (g)")
    axes[0].set_title("Pure lateral limit")
    axes[0].grid(True, alpha=0.4)

    axes[1].set_xlabel("Velocity (m/s)")
    axes[1].set_ylabel("Max |ax| (g)")
    axes[1].set_title("Pure longitudinal limits")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.4)

    fig.tight_layout()
    return fig


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Tunable parameters ──────────────────────────────────────────────────
    VELOCITY   = 30.0                     # m/s  — reference speed for point estimates
    VELOCITIES = np.linspace(1, 30, 30)  # m/s  — range for limit-vs-velocity plot
    CAR        = nominal_car
    CAR_LABEL  = "nominal_car"
    # ────────────────────────────────────────────────────────────────────────

    # Point estimates at reference velocity
    ay_max   = find_max_lateral(CAR, VELOCITY)
    ax_brake = find_max_longitudinal(CAR, VELOCITY, direction="brake")
    ax_accel = find_max_longitudinal(CAR, VELOCITY, direction="accel")
    print(f"[{CAR_LABEL}]  v={VELOCITY} m/s  LLTD={CAR.lltd_rear}")
    print(f"  max lateral:       {ay_max:+.3f} g")
    print(f"  max braking:      +{ax_brake:.3f} g")
    print(f"  max acceleration: -{ax_accel:.3f} g")

    plot_limits_vs_velocity(CAR, VELOCITIES, label=CAR_LABEL)
    plot_mu_curves()

    plt.show()
