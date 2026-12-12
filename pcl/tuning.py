"""PID tuning rules. Each returns (Kc, tauI, tauD) for the ideal (ISA) form.

Model-based rules use an FOPDT model  K e^{-theta s}/(tau s + 1);
the ultimate-gain rules use (Ku, Pu) from a relay test or frequency analysis.
"""

import numpy as np
from scipy.optimize import brentq

INF = np.inf


# --------------------------------------------------- open-loop / model based
def ziegler_nichols_open(K, tau, theta, mode="PI"):
    if mode == "PI":
        return 0.9 * tau / (K * theta), 3.33 * theta, 0.0
    return 1.2 * tau / (K * theta), 2.0 * theta, 0.5 * theta


def cohen_coon(K, tau, theta, mode="PI"):
    r = theta / tau
    if mode == "PI":
        return (1 / K) * (1 / r) * (0.9 + r / 12), theta * (30 + 3 * r) / (9 + 20 * r), 0.0
    return ((1 / K) * (1 / r) * (4 / 3 + r / 4), theta * (32 + 6 * r) / (13 + 8 * r),
            4 * theta / (11 + 2 * r))


def imc_pid(K, tau, theta, lam=None):
    """IMC-based PID for FOPDT with a first-order Pade approximation (Rivera et al. 1986)."""
    lam = theta if lam is None else lam
    return (2 * tau + theta) / (K * (2 * lam + theta)), tau + theta / 2, tau * theta / (2 * tau + theta)


def simc(K, tau, theta, tau_c=None, tau2=0.0):
    """Skogestad's SIMC rules. PI for FOPDT; PID (converted from series form) if tau2 > 0."""
    tau_c = theta if tau_c is None else tau_c
    Kc = tau / (K * (tau_c + theta))
    tauI = min(tau, 4 * (tau_c + theta))
    if tau2 <= 0:
        return Kc, tauI, 0.0
    # series PID (Kc', tauI', tauD'=tau2) -> ideal form
    f = 1 + tau2 / tauI
    return Kc * f, tauI + tau2, tauI * tau2 / (tauI + tau2)


# ------------------------------------------------------------ ultimate gain
def ziegler_nichols_closed(Ku, Pu, mode="PI"):
    if mode == "PI":
        return 0.45 * Ku, Pu / 1.2, 0.0
    return 0.6 * Ku, Pu / 2.0, Pu / 8.0


def tyreus_luyben(Ku, Pu, mode="PI"):
    if mode == "PI":
        return Ku / 3.2, 2.2 * Pu, 0.0
    return Ku / 2.2, 2.2 * Pu, Pu / 6.3


def ultimate_fopdt(K, tau, theta):
    """Exact ultimate gain and period of an FOPDT under P-control.

    Phase crossover: theta*w + atan(tau*w) = pi;  Ku = sqrt(1 + (tau w)^2) / |K|.
    """
    w = brentq(lambda w: theta * w + np.arctan(tau * w) - np.pi, 1e-9, np.pi / theta)
    return np.sqrt(1 + (tau * w) ** 2) / abs(K), 2 * np.pi / w


RULES = {
    "Ziegler-Nichols": ziegler_nichols_open,
    "Cohen-Coon": cohen_coon,
    "IMC": lambda K, tau, theta, mode="PID": imc_pid(K, tau, theta),
    "SIMC": lambda K, tau, theta, mode="PI": simc(K, tau, theta),
}


def blt(G, target_db=None, F_range=(1.0, 20.0), w=None):
    """Luyben's biggest-log-modulus tuning for decentralized PI control.

    1. Ziegler-Nichols PI settings for each diagonal loop on its own
       (Kc = Ku/2.2, tauI = Pu/1.2).
    2. Detune every loop by a common factor F (Kc/F, tauI*F) until the
       biggest log modulus  L_cm = 20 log|W/(1+W)|,  W = -1 + det(I + G Gc),
       peaks at 2N dB (N = number of loops), the multivariable analogue of a
       +2 dB closed-loop log modulus for a single loop.
    Returns (Kc array, tauI array, F).
    """
    from .analysis import biggest_log_modulus
    n = len(G)
    target_db = 2.0 * n if target_db is None else target_db
    w = np.logspace(-3, 1, 600) if w is None else w
    Kzn, Izn = [], []
    for i in range(n):
        g = G[i][i]
        K, tau, theta = g.gain, g.den[0] / g.den[-1], g.delay
        Ku, Pu = ultimate_fopdt(K, tau, theta)
        Kzn.append(np.sign(K) * Ku / 2.2)
        Izn.append(Pu / 1.2)
    Kzn, Izn = np.array(Kzn), np.array(Izn)
    peak = lambda F: biggest_log_modulus(G, Kzn / F, Izn * F, w).max() - target_db
    F = brentq(peak, *F_range)
    return Kzn / F, Izn * F, F
