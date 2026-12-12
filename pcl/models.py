"""Process models for control studies: transfer functions with dead time,
simulated exactly in discrete time.

A transfer function  G(s) = K * num(s)/den(s) * exp(-theta s)  is converted
to a state-space realization and discretized with a zero-order hold at the
controller's sample time dt. That is exact for piecewise-constant inputs,
which is what a digital controller produces. Dead time is a FIFO buffer of
past inputs. Integer multiples of dt are exact; any fraction is handled by
splitting the hold interval (a "modified z-transform" style correction).
"""

import copy

import numpy as np
from scipy import signal


class TF:
    """SISO transfer function num(s)/den(s) * exp(-delay * s)."""

    def __init__(self, num, den, delay=0.0):
        self.num = np.atleast_1d(np.asarray(num, dtype=float))
        self.den = np.atleast_1d(np.asarray(den, dtype=float))
        self.delay = float(delay)

    @classmethod
    def fopdt(cls, K, tau, theta=0.0):
        """K e^{-theta s} / (tau s + 1)"""
        return cls([K], [tau, 1.0], theta)

    @classmethod
    def sopdt(cls, K, tau1, tau2, theta=0.0):
        """K e^{-theta s} / ((tau1 s + 1)(tau2 s + 1))"""
        return cls([K], np.polymul([tau1, 1.0], [tau2, 1.0]), theta)

    @property
    def gain(self):
        return self.num[-1] / self.den[-1]

    def __call__(self, s):
        """Evaluate G at complex s (array OK)."""
        s = np.asarray(s, dtype=complex)
        return np.polyval(self.num, s) / np.polyval(self.den, s) * np.exp(-self.delay * s)

    def freq(self, w):
        return self(1j * np.asarray(w, dtype=float))

    def __repr__(self):
        return f"TF(num={self.num.tolist()}, den={self.den.tolist()}, delay={self.delay})"


class DiscreteTF:
    """Exact ZOH simulation of a TF at sample time dt. Call .step(u) each sample."""

    def __init__(self, tf, dt):
        self.tf, self.dt = tf, dt
        A, B, C, D = signal.tf2ss(tf.num, tf.den)
        n_delay = tf.delay / dt
        self.nd = int(np.floor(n_delay + 1e-9))
        frac = n_delay - self.nd          # fractional delay in [0, 1)
        n = A.shape[0]
        if n == 0:                          # static gain
            self.Ad, self.B1, self.B2 = np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((0, 1))
            self.C, self.D = np.zeros((1, 0)), np.atleast_2d(D)
        else:
            # Within a sample the plant sees the older input for `frac*dt`
            # then the newer one for the rest: x+ = Ad x + B1 u_old + B2 u_new
            Ad, Bfull = _zoh(A, B, dt)
            _, Bfrac = _zoh(A, B, (1.0 - frac) * dt)
            self.Ad = Ad
            self.B2 = Bfrac                                  # newest input acts for (1-frac) dt
            self.B1 = Bfull - Bfrac if frac > 0 else np.zeros_like(Bfull)
            self.C, self.D = C, D
        self.reset()

    def reset(self, u0=0.0):
        n = self.Ad.shape[0]
        # start at steady state for input u0
        if n and u0 != 0.0:
            x = np.linalg.solve(np.eye(n) - self.Ad, (self.B1 + self.B2).ravel() * u0)
        else:
            x = np.zeros(n)
        self.x = x
        self.buf = [u0] * (self.nd + 1)
        self.y = float((self.C @ self.x)[0] + self.D[0, 0] * u0) if n else float(self.D[0, 0] * u0)

    def output(self):
        """Current output y(k) (before applying this sample's input)."""
        return self.y

    def step(self, u):
        """Apply input u over the next sample; returns the output at the next sample."""
        self.buf.append(float(u))
        u_new = self.buf[-1 - self.nd]
        u_old = self.buf[-2 - self.nd]
        self.buf.pop(0)
        if self.Ad.shape[0]:
            self.x = self.Ad @ self.x + self.B1.ravel() * u_old + self.B2.ravel() * u_new
            self.y = float((self.C @ self.x)[0] + self.D[0, 0] * u_new)
        else:
            self.y = float(self.D[0, 0] * u_new)
        return self.y

    def copy(self):
        return copy.deepcopy(self)


class MIMO:
    """Matrix of SISO transfer functions, G[i][j]: input j -> output i."""

    def __init__(self, G, dt):
        self.G = G
        self.ny, self.nu = len(G), len(G[0])
        self.dt = dt
        self.blocks = [[DiscreteTF(g, dt) for g in row] for row in G]

    def gain(self):
        return np.array([[g.gain for g in row] for row in self.G])

    def reset(self):
        for row in self.blocks:
            for b in row:
                b.reset()

    def output(self):
        return np.array([sum(b.output() for b in row) for row in self.blocks])

    def step(self, u):
        return np.array([sum(b.step(u[j]) for j, b in enumerate(row)) for row in self.blocks])

    def copy(self):
        return copy.deepcopy(self)


def _expm(M):
    from scipy.linalg import expm
    return expm(M)


def _zoh(A, B, T):
    """Exact zero-order-hold discretization via the augmented matrix exponential."""
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * T
    M[:n, n:] = B * T
    E = _expm(M)
    return E[:n, :n], E[:n, n:]


def wood_berry(dt=1.0):
    """Wood & Berry (1973) methanol-water distillation column, time in minutes.

    Outputs: top and bottom methanol compositions (mol %).
    Inputs: reflux flow and reboiler steam flow (lb/min).
    Disturbance: feed flow rate.
    """
    G = [[TF.fopdt(12.8, 16.7, 1.0), TF.fopdt(-18.9, 21.0, 3.0)],
         [TF.fopdt(6.6, 10.9, 7.0), TF.fopdt(-19.4, 14.4, 3.0)]]
    Gd = [TF.fopdt(3.8, 14.9, 8.1), TF.fopdt(4.9, 13.2, 3.4)]
    return G, Gd
