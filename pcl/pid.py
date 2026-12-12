"""Industrial-style PID controller.

    u = Kc [ (b r - y) + (1/tauI) * integral(e) + tauD * d(c r - y)/dt ] + u_bias + feedforward

Features that matter in real plants, and that textbook PID leaves out:

* **Setpoint weighting** (b, c): with c = 0 the derivative acts on the
  measurement only, so a setpoint step doesn't produce a "derivative kick".
* **Derivative filter**: the D term is low-pass filtered with time constant
  tauD / N, otherwise it amplifies measurement noise.
* **Output limits with anti-windup by back-calculation**: when the valve
  saturates, the integral is driven back toward the achievable output with
  tracking time constant Tt instead of winding up and causing a long overshoot.
* **Rate limit** on the output (valve slew rate).
* **Bumpless manual/auto transfer**.
"""

import numpy as np


class PID:
    def __init__(self, Kc, tauI=np.inf, tauD=0.0, dt=1.0, b=1.0, c=0.0, N=10.0,
                 u_min=-np.inf, u_max=np.inf, du_max=np.inf, Tt=None, u_bias=0.0,
                 anti_windup=True):
        self.Kc, self.tauI, self.tauD, self.dt = Kc, tauI, tauD, dt
        self.b, self.c, self.N = b, c, N
        self.u_min, self.u_max, self.du_max = u_min, u_max, du_max
        self.Tt = Tt if Tt is not None else (np.sqrt(tauI * tauD) if tauD > 0 and np.isfinite(tauI)
                                             else (tauI if np.isfinite(tauI) else 1.0))
        self.anti_windup = anti_windup
        self.u_bias = u_bias
        self.reset()

    def reset(self, u0=None):
        self.I = 0.0
        self.D = 0.0
        self.prev_d_arg = None
        self.u = self.u_bias if u0 is None else u0
        self.auto = True

    def set_manual(self, u):
        self.auto = False
        self.u = u

    def set_auto(self, r, y):
        """Bumpless transfer: initialize the integral so the output doesn't jump."""
        self.auto = True
        P = self.Kc * (self.b * r - y)
        self.I = self.u - self.u_bias - P - self.D

    def update(self, r, y, ff=0.0):
        if not self.auto:
            return self.u
        dt = self.dt
        P = self.Kc * (self.b * r - y)
        d_arg = self.c * r - y
        if self.tauD > 0:
            if self.prev_d_arg is None:
                self.prev_d_arg = d_arg
            Tf = self.tauD / self.N
            # backward-Euler discretization of the filtered derivative
            self.D = (Tf * self.D + self.Kc * self.tauD * (d_arg - self.prev_d_arg)) / (Tf + dt)
        self.prev_d_arg = d_arg
        v = self.u_bias + P + self.I + self.D + ff
        u = min(max(v, self.u_min), self.u_max)
        u = min(max(u, self.u - self.du_max * dt), self.u + self.du_max * dt)
        if np.isfinite(self.tauI):
            e = r - y
            self.I += self.Kc * dt / self.tauI * e
            if self.anti_windup:
                self.I += dt / self.Tt * (u - v)
        self.u = u
        return u


class LeadLag:
    """Discrete lead-lag  K (T_lead s + 1)/(T_lag s + 1)  (Tustin), for feedforward."""

    def __init__(self, K, T_lead, T_lag, dt):
        self.K = K
        a = 2 * T_lag / dt
        bb = 2 * T_lead / dt
        self.b0, self.b1 = K * (bb + 1) / (a + 1), K * (1 - bb) / (a + 1)
        self.a1 = (1 - a) / (a + 1)
        self.x_prev = 0.0
        self.y_prev = 0.0

    def update(self, x):
        y = self.b0 * x + self.b1 * self.x_prev - self.a1 * self.y_prev
        self.x_prev, self.y_prev = x, y
        return y
