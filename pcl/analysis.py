"""Performance metrics, frequency-domain robustness and multivariable interaction."""

import numpy as np


# ------------------------------------------------------------ time domain
def step_metrics(t, y, r_final, y0=0.0, band=0.02):
    """Overshoot (%), 10-90% rise time, 2% settling time, IAE/ISE/ITAE for a setpoint step."""
    t, y = np.asarray(t), np.asarray(y)
    span = r_final - y0
    e = r_final - y
    dt = np.diff(t, prepend=t[0])
    frac = (y - y0) / span
    over = max(0.0, (frac.max() - 1.0) * 100)
    try:
        t10 = t[np.argmax(frac >= 0.1)]
        t90 = t[np.argmax(frac >= 0.9)]
        rise = t90 - t10 if frac.max() >= 0.9 else np.nan
    except ValueError:
        rise = np.nan
    outside = np.where(np.abs(frac - 1.0) > band)[0]
    settle = t[outside[-1] + 1] if outside.size and outside[-1] + 1 < len(t) else (np.nan if outside.size else t[0])
    return {
        "overshoot_%": over,
        "rise_time": rise,
        "settling_time": settle,
        "IAE": float(np.sum(np.abs(e) * dt)),
        "ISE": float(np.sum(e * e * dt)),
        "ITAE": float(np.sum(t * np.abs(e) * dt)),
    }


def iae(t, e):
    return float(np.sum(np.abs(e) * np.diff(t, prepend=t[0])))


# ------------------------------------------------------- frequency domain
def pid_freq(Kc, tauI, tauD, w, N=10.0):
    s = 1j * np.asarray(w, dtype=float)
    I = 0.0 if not np.isfinite(tauI) else 1.0 / (tauI * s)
    D = tauD * s / (1 + tauD * s / N) if tauD > 0 else 0.0
    return Kc * (1 + I + D)


def margins(L, w):
    """Gain margin, phase margin (deg), max sensitivity Ms and crossover frequencies of L(jw)."""
    L = np.asarray(L)
    mag = np.abs(L)
    phase = np.unwrap(np.angle(L))
    # gain crossover |L| = 1
    i = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    pm, wc = np.nan, np.nan
    if i.size:
        k = i[0]
        f = (1 - mag[k]) / (mag[k + 1] - mag[k])
        wc = w[k] + f * (w[k + 1] - w[k])
        ph = phase[k] + f * (phase[k + 1] - phase[k])
        pm = np.degrees(ph + np.pi)
    # phase crossover phase = -180 deg
    j = np.where((phase[:-1] > -np.pi) & (phase[1:] <= -np.pi))[0]
    gm, w180 = np.inf, np.nan
    if j.size:
        k = j[0]
        f = (-np.pi - phase[k]) / (phase[k + 1] - phase[k])
        w180 = w[k] + f * (w[k + 1] - w[k])
        gm = 1.0 / (mag[k] + f * (mag[k + 1] - mag[k]))
    Ms = float(np.max(1.0 / np.abs(1 + L)))
    return {"GM": gm, "PM_deg": pm, "Ms": Ms, "w_c": wc, "w_180": w180}


# ------------------------------------------------------------- MIMO tools
def rga(K):
    """Relative gain array  Lambda = K .* (K^-1)^T."""
    K = np.asarray(K, dtype=float)
    return K * np.linalg.inv(K).T


def niederlinski(K):
    """Niederlinski index det(K) / prod(diag(K)). Negative => the diagonal pairing is
    unstable under integral control."""
    K = np.asarray(K, dtype=float)
    return np.linalg.det(K) / np.prod(np.diag(K))


def biggest_log_modulus(G, Kc, tauI, w):
    """Luyben's L_cm(w) = 20 log10 |W / (1 + W)| with W = -1 + det(I + G Gc)."""
    n = len(G)
    out = np.empty(len(w))
    for k, wk in enumerate(w):
        Gm = np.array([[G[i][j].freq(wk) for j in range(n)] for i in range(n)], dtype=complex)
        Gc = np.diag([pid_freq(Kc[i], tauI[i], 0.0, wk) for i in range(n)])
        W = -1 + np.linalg.det(np.eye(n) + Gm @ Gc)
        out[k] = 20 * np.log10(abs(W / (1 + W)))
    return out
