import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from dataclasses import dataclass


@dataclass
class Car:
    car_mass: float      # kg
    driver_mass: float   # kg
    trackwidth: float    # m
    wheelbase: float     # m
    cg_height: float     # m
    cg_bias_rear: float  # fraction
    cla: float
    cop_bias_rear: float # fraction
    air_density: float   # kg/m^3
    lltd_rear: float     # fraction
    lltd_min: float      # fraction
    lltd_max: float      # fraction


nominal_car = Car(
    car_mass=199.58,
    driver_mass=68.0,
    trackwidth=1.24,
    wheelbase=1.535,
    cg_height=0.307,
    cg_bias_rear=0.52,
    cla=2.90,
    cop_bias_rear=0.55,
    air_density=1.225,
    lltd_rear=0.55,
    lltd_min=0.45,
    lltd_max=0.65,
)

loads_car = Car(
    car_mass=199.58,
    driver_mass=90.0,
    trackwidth=1.24,
    wheelbase=1.535,
    cg_height=0.309,
    cg_bias_rear=0.52,
    cla=3.6,
    cop_bias_rear=0.55,
    air_density=1.225,
    lltd_rear=0.55,
    lltd_min=0.45,
    lltd_max=0.65,
)


def print_car_summary(car: Car, label: str = None):
    """Print all car parameters with units."""
    tag = label or "Car"
    print(f"=== {tag} ===")
    print(f"  car_mass:       {car.car_mass:>8.2f}  kg")
    print(f"  driver_mass:    {car.driver_mass:>8.2f}  kg")
    print(f"  total_mass:     {car.car_mass + car.driver_mass:>8.2f}  kg")
    print(f"  trackwidth:     {car.trackwidth:>8.3f}  m")
    print(f"  wheelbase:      {car.wheelbase:>8.3f}  m")
    print(f"  cg_height:      {car.cg_height:>8.3f}  m")
    print(f"  cg_bias_rear:   {car.cg_bias_rear:>8.2f}  fraction  ({car.cg_bias_rear*100:.1f}% rear)")
    print(f"  cla:            {car.cla:>8.2f}  -")
    print(f"  cop_bias_rear:  {car.cop_bias_rear:>8.2f}  fraction  ({car.cop_bias_rear*100:.1f}% rear)")
    print(f"  air_density:    {car.air_density:>8.3f}  kg/m^3")
    print(f"  lltd_rear:      {car.lltd_rear:>8.2f}  fraction  ({car.lltd_rear*100:.1f}% rear)")


def calc_corner_weights(car: Car, velocity: float, ax_g: float, ay_g: float,
                        lltd_rear_override: float = None, verbose: bool = False,
                        label: str = None, return_breakdown: bool = False):
    """
    Calculate vehicle corner weights [N].

    car:                  Car object
    velocity:             m/s
    ax_g:                 longitudinal acceleration in g's (positive = braking)
    ay_g:                 lateral acceleration in g's (positive = right turn, loads left)
    lltd_rear_override:   optional, overrides car.lltd_rear
    verbose:              print state and corner weights
    label:                name shown in verbose output
    return_breakdown:     if True, return (corners, breakdown) instead of corners
    """
    g = 9.81
    lltd_rear = lltd_rear_override if lltd_rear_override is not None else car.lltd_rear

    total_mass = car.car_mass + car.driver_mass
    total_weight = total_mass * g

    # Static axle loads
    front_static = total_weight * (1 - car.cg_bias_rear)
    rear_static = total_weight * car.cg_bias_rear

    # Aero downforce
    downforce = 0.5 * car.air_density * velocity**2 * car.cla
    front_aero = downforce * (1 - car.cop_bias_rear)
    rear_aero = downforce * car.cop_bias_rear

    # Total axle normal loads
    front_axle = front_static + front_aero
    rear_axle = rear_static + rear_aero

    # Longitudinal load transfer (positive ax = braking = loads front)
    long_transfer = (total_mass * ax_g * g * car.cg_height) / car.wheelbase
    front_axle += long_transfer
    rear_axle -= long_transfer

    # Lateral load transfer (positive ay = right turn = loads left)
    total_lat_transfer = (total_mass * ay_g * g * car.cg_height) / car.trackwidth

    # Per-corner component breakdown
    fl_static, fr_static = front_static / 2, front_static / 2
    rl_static, rr_static = rear_static / 2,  rear_static / 2

    fl_aero, fr_aero = front_aero / 2, front_aero / 2
    rl_aero, rr_aero = rear_aero / 2,  rear_aero / 2

    fl_long = fr_long = +long_transfer / 2
    rl_long = rr_long = -long_transfer / 2

    lat_base = total_lat_transfer / 2
    fl_lat, rl_lat = +lat_base, +lat_base
    fr_lat, rr_lat = -lat_base, -lat_base

    # LLTD redistribution: deviation from 50/50 baseline
    # lltd_rear > 0.5 shifts load toward rear loaded corner (RL), away from FL
    lltd_dev = total_lat_transfer * (lltd_rear - 0.5)
    fl_lltd, fr_lltd = -lltd_dev, +lltd_dev
    rl_lltd, rr_lltd = +lltd_dev, -lltd_dev

    fl = fl_static + fl_aero + fl_long + fl_lat + fl_lltd
    fr = fr_static + fr_aero + fr_long + fr_lat + fr_lltd
    rl = rl_static + rl_aero + rl_long + rl_lat + rl_lltd
    rr = rr_static + rr_aero + rr_long + rr_lat + rr_lltd

    corners = {"FL": fl, "FR": fr, "RL": rl, "RR": rr}

    breakdown = {
        "FL": {"static": fl_static, "aero": fl_aero, "long_transfer": fl_long,
               "lat_transfer": fl_lat, "lltd_50:50_diff": fl_lltd},
        "FR": {"static": fr_static, "aero": fr_aero, "long_transfer": fr_long,
               "lat_transfer": fr_lat, "lltd_50:50_diff": fr_lltd},
        "RL": {"static": rl_static, "aero": rl_aero, "long_transfer": rl_long,
               "lat_transfer": rl_lat, "lltd_50:50_diff": rl_lltd},
        "RR": {"static": rr_static, "aero": rr_aero, "long_transfer": rr_long,
               "lat_transfer": rr_lat, "lltd_50:50_diff": rr_lltd},
    }

    if verbose:
        tag = label or "Car"
        print(f"=== {tag} ===")
        print(f"  State: velocity={velocity} m/s  ax={ax_g} g  ay={ay_g} g")
        print(f"  FL: {fl:6.1f}    FR: {fr:6.1f}")
        print(f"  RL: {rl:6.1f}    RR: {rr:6.1f}")
        print(f"  Total: {sum(corners.values()):.1f} N")

    if return_breakdown:
        return corners, breakdown
    return corners


def fz_sweep(car, velocity, ax_min, ax_max, ay_max, n_steps, n_lltd):
    """
    Sweep corner loads along the g-g ellipse boundary.
    ay is assumed symmetric; the positive half-ellipse (θ: 0 → π) is swept.
    ax limits may differ for braking vs acceleration.
    LLTD range is taken from car.lltd_min / car.lltd_max.

    Returns:
        ax_pts:     1D array of ax values along the ellipse [g]
        ay_pts:     1D array of ay values along the ellipse [g]
        lltd_range: 1D array of LLTD values
        loads:      dict with keys "FL","FR","RL","RR",
                    each a 2D array of shape (n_lltd, n_steps) [N]
    """
    theta      = np.linspace(0, np.pi, n_steps)
    ax_pts     = np.where(np.cos(theta) >= 0,
                          ax_max * np.cos(theta),
                          abs(ax_min) * np.cos(theta))
    ay_pts     = ay_max * np.sin(theta)
    lltd_range = np.linspace(car.lltd_min, car.lltd_max, n_lltd)

    loads = {c: np.zeros((n_lltd, n_steps)) for c in ("FL", "FR", "RL", "RR")}

    for i, lltd in enumerate(lltd_range):
        for k in range(n_steps):
            corners = calc_corner_weights(car, velocity, ax_pts[k], ay_pts[k],
                                          lltd_rear_override=lltd)
            for c in loads:
                loads[c][i, k] = corners[c]

    return ax_pts, ay_pts, lltd_range, loads


def _is_loaded_corner(arr, ay_pts):
    """Return True if this corner loads up with lateral (max is critical),
    False if it unloads (min is critical).
    Detected by comparing mean Fz at peak-ay vs mean Fz at ay=0."""
    ay_peak_idx = np.argmax(ay_pts)
    return arr[:, ay_peak_idx].mean() > arr[:, 0].mean()


def print_peak_loads(ax_pts, ay_pts, lltd_range, loads):
    """Print a summary table of critical Fz per corner and the inputs that achieve it."""
    print(f"\n{'Corner':>6} | {'Type':>4} | {'Crit Fz (N)':>11} | {'ax (g)':>8} | {'ay (g)':>8} | {'LLTD':>6}")
    print("-" * 60)
    for corner, arr in loads.items():
        if _is_loaded_corner(arr, ay_pts):
            i, k = np.unravel_index(arr.argmax(), arr.shape)
            label = " max"
        else:
            i, k = np.unravel_index(arr.argmin(), arr.shape)
            label = " min"
        print(f"{corner:>6} | {label} | {arr[i,k]:>11.1f} | {ax_pts[k]:>+8.3f} | "
              f"{ay_pts[k]:>+8.3f} | {lltd_range[i]:>6.3f}")


def get_peak_breakdown(car, velocity, ax_pts, ay_pts, lltd_range, loads):
    """
    For each corner, find its critical (min or max) point from the sweep,
    then re-run calc_corner_weights to get the force breakdown at that state.

    Returns a dict keyed by corner name, each value containing:
        fz, breakdown (per-component dict), ax_g, ay_g, lltd
    """
    result = {}
    for corner, arr in loads.items():
        if _is_loaded_corner(arr, ay_pts):
            i, k = np.unravel_index(arr.argmax(), arr.shape)
        else:
            i, k = np.unravel_index(arr.argmin(), arr.shape)
        _, bd = calc_corner_weights(car, velocity, ax_pts[k], ay_pts[k],
                                    lltd_rear_override=lltd_range[i],
                                    return_breakdown=True)
        result[corner] = {"fz": arr[i, k], "breakdown": bd[corner],
                          "ax_g": ax_pts[k], "ay_g": ay_pts[k], "lltd": lltd_range[i]}
    return result


def print_peak_breakdown(peak_bd):
    """Print a table of per-component force contributions at each corner's critical load."""
    components = ["static", "aero", "long_transfer", "lat_transfer", "lltd_50:50_diff"]
    comp_labels = ["static", "aero", "long transfer", "lat transfer", "50:50 lltd delta"]
    corners = ["FL", "FR", "RL", "RR"]
    col_w = 13

    print(f"\n{'=== Force Breakdown at Critical Loads ==='}")
    header = f"{'':18}" + "".join(f"{c:>{col_w}}" for c in corners)
    sep = "-" * len(header)
    print(f"\n{header}")
    print(sep)
    for comp, label in zip(components, comp_labels):
        row = f"{label:<18}"
        for corner in corners:
            row += f"{peak_bd[corner]['breakdown'][comp]:>{col_w}.1f}"
        print(row)
    print(sep)
    total_row = f"{'TOTAL':<18}" + "".join(f"{peak_bd[c]['fz']:>{col_w}.1f}" for c in corners)
    print(total_row)



def plot_peak_breakdown(peak_bd):
    """Stacked bar chart of per-component force contributions at each corner's critical load."""
    components = ["static", "aero", "long_transfer", "lat_transfer", "lltd_50:50_diff"]
    comp_labels = ["static", "aero", "long transfer", "lat transfer", "50:50 lltd delta"]
    corners = ["FL", "FR", "RL", "RR"]
    x = np.arange(len(corners))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(9, 6))
    bottoms_pos = np.zeros(len(corners))
    bottoms_neg = np.zeros(len(corners))

    for idx, (comp, label) in enumerate(zip(components, comp_labels)):
        color = colors[idx % len(colors)]
        vals = np.array([peak_bd[c]["breakdown"][comp] for c in corners])
        pos = np.where(vals > 0, vals, 0.0)
        neg = np.where(vals < 0, vals, 0.0)
        ax.bar(x, pos, bottom=bottoms_pos, color=color, label=label)
        ax.bar(x, neg, bottom=bottoms_neg, color=color, alpha=0.6)
        bottoms_pos += pos
        bottoms_neg += neg

    bar_width = 0.8  # matplotlib default
    for i, corner in enumerate(corners):
        total = peak_bd[corner]["fz"]
        va = "bottom" if total >= 0 else "top"
        ax.annotate(f"{total:.0f} N (Net)", xy=(x[i], total), ha="center", va=va, fontsize=9)
        ax.plot([x[i] - bar_width / 2, x[i] + bar_width / 2], [total, total],
                color="black", linewidth=2.0, solid_capstyle="butt", zorder=5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(corners)
    ax.set_ylabel("Fz (N)")
    ax.set_title("Force Breakdown at Critical Corner Loads (tires at different car states)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def _ellipse_fig(ax_pts, ay_pts, lltd_range, loads, suptitle):
    """2x2 figure: one subplot per corner, one 3D iso-line per LLTD value.
    Dot marks the critical load: red=max for loaded corners, blue=min for unloaded corners."""
    fig = plt.figure(figsize=(12, 9))
    fig.suptitle(suptitle, fontsize=13, fontweight="bold")

    positions = {"FL": 1, "FR": 2, "RL": 3, "RR": 4}
    for corner, pos in positions.items():
        ax3d = fig.add_subplot(2, 2, pos, projection="3d")
        arr = loads[corner]

        if _is_loaded_corner(arr, ay_pts):
            i, k = np.unravel_index(arr.argmax(), arr.shape)
            crit_val = arr[i, k]
            dot_color = "red"
            kind = "max"
        else:
            i, k = np.unravel_index(arr.argmin(), arr.shape)
            crit_val = arr[i, k]
            dot_color = "blue"
            kind = "min"

        for li, lltd in enumerate(lltd_range):
            ax3d.plot(ay_pts, ax_pts, arr[li], linewidth=1.5,
                      label=f"{lltd:.2f}")

        ax3d.plot(ay_pts, ax_pts, np.zeros_like(ay_pts),
                  color="black", linewidth=1.5, label="GG bound")
        ax3d.plot([ay_pts[k], ay_pts[k]], [ax_pts[k], ax_pts[k]], [0, crit_val],
                  color=dot_color, linewidth=1.2, alpha=0.4)
        ax3d.scatter([ay_pts[k]], [ax_pts[k]], [crit_val],
                     color=dot_color, s=60, zorder=5)
        ax3d.set_title(f"{corner}  —  {kind} {crit_val:.0f} N")
        ax3d.set_xlabel("ay (g)")
        ax3d.set_ylabel("ax (g)")
        ax3d.set_zlabel("Fz (N)")
        ax3d.legend(title="LLTD", fontsize=6, loc="upper left")

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    from accel_limits import find_max_lateral, find_max_longitudinal

    # ── Tunable parameters ──────────────────────────────────────────────────
    CAR      = nominal_car
    VELOCITY = 30.0  # m/s
    N_STEPS  = 20    # points along the ellipse boundary
    N_LLTD   = 5     # number of LLTD steps
    # ────────────────────────────────────────────────────────────────────────

    CAR_LABEL = "nominal_car"
    print_car_summary(CAR, CAR_LABEL)
    print()

    # Derive ax/ay limits from tyre model at nominal LLTD
    AY_MAX = find_max_lateral(CAR, VELOCITY)
    AX_MAX = find_max_longitudinal(CAR, VELOCITY, direction="brake")
    AX_MIN = -find_max_longitudinal(CAR, VELOCITY, direction="accel")
    print(f"Friction limits at v={VELOCITY} m/s  (LLTD={CAR.lltd_rear}):")
    print(f"  AY_MAX = {AY_MAX:+.3f} g")
    print(f"  AX_MAX = {AX_MAX:+.3f} g  (braking)")
    print(f"  AX_MIN = {AX_MIN:+.3f} g  (acceleration)")
    print()

    # Run the sweep
    ax_pts, ay_pts, lltd_range, loads = fz_sweep(
        CAR, VELOCITY,
        AX_MIN, AX_MAX, AY_MAX,
        N_STEPS, N_LLTD,
    )

    # Summary
    print(f"Sweep: v={VELOCITY} m/s  ax=[{AX_MIN:.3f},{AX_MAX:.3f}] g  ay=[0,{AY_MAX:.3f}] g"
          f"  LLTD=[{CAR.lltd_min},{CAR.lltd_max}]  steps={N_STEPS}  lltd_steps={N_LLTD}")
    print_peak_loads(ax_pts, ay_pts, lltd_range, loads)

    peak_bd = get_peak_breakdown(CAR, VELOCITY, ax_pts, ay_pts, lltd_range, loads)
    print_peak_breakdown(peak_bd)

    _ellipse_fig(
        ax_pts, ay_pts, lltd_range, loads,
        f"Tire Fz Envelope ({CAR_LABEL})  |  v={VELOCITY} m/s  LLTD=[{CAR.lltd_min},{CAR.lltd_max}]"
        f"  ax=[{AX_MIN:.2f},{AX_MAX:.2f}] g  ay=[0,{AY_MAX:.2f}] g",
    )
    plot_peak_breakdown(peak_bd)

    plt.show()
