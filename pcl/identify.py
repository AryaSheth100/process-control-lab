"""Process identification: FOPDT fits from step tests and relay auto-tuning."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def fopdt_step(t, K, tau, theta, du=1.0):
    """Response of K e^{-theta s}/(tau s + 1) to a step of size du at t = 0."""
    t = np.asarray(t, dtype=float)
    return np.where(t > theta, K * du * (1 - np.exp(-(t - theta) / max(tau, 1e-12))), 0.0)


def fit_fopdt(t, y, du=1.0, y0=None):
    """Least-squares FOPDT fit to step-test data. Returns (K, tau, theta)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    y0 = y[0] if y0 is None else y0
    dy = y - y0
    K0 = dy[-max(3, len(dy) // 20):].mean() / du
    # two-point (Smith) method for the starting guess
    K2, tau2, th2 = two_point(t, dy, du, K0)
    sol = least_squares(lambda p: fopdt_step(t, p[0], p[1], p[2], du) - dy, [K2, tau2, th2],
                        bounds=([-np.inf, 1e-6, 0.0], [np.inf, np.inf, t[-1]]))
    return tuple(sol.x)


def two_point(t, dy, du, K=None):
    """Smith's method: times to reach 28.3% and 63.2% of the final change."""
    if K is None:
        K = dy[-1] / du
    frac = dy / (K * du)
    t28 = np.interp(0.283, frac, t) if np.all(np.diff(frac) >= -1e-9) else t[np.argmax(frac >= 0.283)]
    t63 = np.interp(0.632, frac, t) if np.all(np.diff(frac) >= -1e-9) else t[np.argmax(frac >= 0.632)]
    tau = 1.5 * (t63 - t28)
    return K, tau, max(t63 - tau, 0.0)


@dataclass
class RelayResult:
    Ku: float
    Pu: float
    amplitude: float
    t: np.ndarray
    y: np.ndarray
    u: np.ndarray


def relay_autotune(process, d=1.0, eps=0.0, t_end=None, dt=None, setpoint=0.0):
    """Astrom-Hagglund relay feedback test.

    The relay switches the input between +d and -d (with hysteresis eps),
    which forces the loop into a limit cycle at (approximately) the
    ultimate frequency. The describing function of a relay gives
        Ku = 4 d / (pi sqrt(a^2 - eps^2)),   Pu = oscillation period.
    """
    dt = dt or process.dt
    t_end = t_end or 400 * dt
    n = int(t_end / dt)
    process.reset()
    y, u = np.zeros(n), np.zeros(n)
    sign = 1.0
    for k in range(n):
        y[k] = process.output()
        e = setpoint - y[k]
        if e > eps:
            sign = 1.0
        elif e < -eps:
            sign = -1.0
        u[k] = sign * d
        process.step(u[k])
    t = np.arange(n) * dt
    # analyze the last half of the record (after transients)
    half = n // 2
    ys = y[half:]
    a = 0.5 * (ys.max() - ys.min())
    up = np.where((u[half:-1] < 0) & (u[half + 1:] > 0))[0]
    Pu = np.mean(np.diff(up)) * dt if len(up) > 1 else np.nan
    Ku = 4 * d / (np.pi * np.sqrt(max(a * a - eps * eps, 1e-30)))
    return RelayResult(Ku, Pu, a, t, y, u)
