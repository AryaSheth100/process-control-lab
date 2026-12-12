"""Dynamic Matrix Control (DMC), the original industrial model predictive controller.

At every sample the controller:

1. predicts the *free response* of the outputs over the horizon P if the
   inputs stayed where they are (from an internal copy of the plant model),
2. corrects it with an output-bias disturbance estimate  d = y_meas - y_model
   (this is what gives offset-free control),
3. chooses the next M input moves  du  to minimize
       sum || W_y (r - y_pred) ||^2 + lam || du ||^2
   with  y_pred = y_free + A du,  where A is the *dynamic matrix* of
   step-response coefficients,
4. subject to bounds on the inputs and on the move sizes (a QP),
5. applies only the first move and repeats (receding horizon).
"""

import numpy as np
from scipy.optimize import minimize

from .models import MIMO


class DMC:
    def __init__(self, G, dt, P=30, M=5, lam=1.0, Wy=None, u_min=None, u_max=None,
                 du_max=None, Gd=None):
        self.model = MIMO(G, dt)
        self.ny, self.nu = self.model.ny, self.model.nu
        self.P, self.M, self.dt = P, M, dt
        self.lam = np.broadcast_to(np.asarray(lam, dtype=float), (self.nu,)).copy()
        self.Wy = np.ones(self.ny) if Wy is None else np.asarray(Wy, dtype=float)
        self.u_min = np.full(self.nu, -np.inf) if u_min is None else np.asarray(u_min, dtype=float)
        self.u_max = np.full(self.nu, np.inf) if u_max is None else np.asarray(u_max, dtype=float)
        self.du_max = np.full(self.nu, np.inf) if du_max is None else np.asarray(du_max, dtype=float)
        self.S = self._step_coefficients(G, dt, P)
        self.A = self._dynamic_matrix()
        self.u = np.zeros(self.nu)
        self.model.reset()

    @staticmethod
    def _step_coefficients(G, dt, P):
        """S[k, i, j]: response of output i, k+1 samples after a unit step in input j."""
        ny, nu = len(G), len(G[0])
        S = np.zeros((P, ny, nu))
        for j in range(nu):
            m = MIMO(G, dt)
            u = np.zeros(nu)
            u[j] = 1.0
            for k in range(P):
                S[k, :, j] = m.step(u)
        return S

    def _dynamic_matrix(self):
        P, M, ny, nu = self.P, self.M, self.ny, self.nu
        A = np.zeros((P * ny, M * nu))
        for k in range(P):
            for m in range(min(k + 1, M)):
                A[k * ny:(k + 1) * ny, m * nu:(m + 1) * nu] = self.S[k - m]
        return A

    def update(self, r, y_meas):
        P, M, ny, nu = self.P, self.M, self.ny, self.nu
        r = np.broadcast_to(np.asarray(r, dtype=float), (ny,))
        bias = y_meas - self.model.output()
        # free response: internal model with inputs held constant
        m = self.model.copy()
        y_free = np.array([m.step(self.u) for _ in range(P)]) + bias
        e = (np.tile(r, P) - y_free.ravel())
        Wy = np.tile(self.Wy, P)
        Lam = np.tile(self.lam, M)
        A = self.A
        H = A.T @ (Wy[:, None] * A) + np.diag(Lam)
        g = -A.T @ (Wy * e)
        # unconstrained optimum
        du = np.linalg.solve(H, -g)
        # cumulative input u_k = u + sum of moves; check bounds
        Tm = np.kron(np.tril(np.ones((M, M))), np.eye(nu))
        u_traj = np.tile(self.u, M) + Tm @ du
        lo_u, hi_u = np.tile(self.u_min, M), np.tile(self.u_max, M)
        dmax = np.tile(self.du_max, M)
        if np.any(u_traj < lo_u - 1e-9) or np.any(u_traj > hi_u + 1e-9) or np.any(np.abs(du) > dmax + 1e-9):
            cons = []
            if np.any(np.isfinite(lo_u)):
                cons.append({"type": "ineq", "fun": lambda x: np.tile(self.u, M) + Tm @ x - lo_u,
                             "jac": lambda x: Tm})
            if np.any(np.isfinite(hi_u)):
                cons.append({"type": "ineq", "fun": lambda x: hi_u - np.tile(self.u, M) - Tm @ x,
                             "jac": lambda x: -Tm})
            bounds = [(-d if np.isfinite(d) else None, d if np.isfinite(d) else None) for d in dmax]
            x0 = np.clip(du, -dmax, dmax)
            sol = minimize(lambda x: 0.5 * x @ H @ x + g @ x, x0, jac=lambda x: H @ x + g,
                           bounds=bounds, constraints=cons, method="SLSQP",
                           options={"ftol": 1e-10, "maxiter": 200})
            du = sol.x
        self.u = np.clip(self.u + du[:nu], self.u_min, self.u_max)
        self.model.step(self.u)
        return self.u.copy()


def simulate_mpc(plant, ctrl, t_end, sp, d=0.0, Gd=None):
    from .models import DiscreteTF
    dt = plant.dt
    n = int(round(t_end / dt))
    plant.reset()
    dists = [DiscreteTF(g, dt) for g in Gd] if Gd is not None else None
    t = np.arange(n) * dt
    Y, U = np.zeros((n, plant.ny)), np.zeros((n, plant.nu))
    for k in range(n):
        Y[k] = plant.output() + (np.array([g.output() for g in dists]) if dists else 0.0)
        r = np.array([s(t[k]) if callable(s) else s for s in sp])
        U[k] = ctrl.update(r, Y[k])
        plant.step(U[k])
        if dists:
            for g in dists:
                g.step(d(t[k]) if callable(d) else d)
    return t, Y, U
