"""Wood-Berry distillation column: interaction analysis, BLT-tuned decentralized PI vs DMC."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt
import numpy as np

from pcl import DMC, MIMO, PID, analysis, sim, simulate_mpc, wood_berry
from pcl.tuning import blt

G, Gd = wood_berry(dt=1.0)
K = MIMO(G, 1.0).gain()
print("steady-state gains:\n", K)
print("RGA:\n", np.round(analysis.rga(K), 3))
print(f"Niederlinski index: {analysis.niederlinski(K):.3f}")
Kc, tI, F = blt(G)
print(f"BLT tuning: F = {F:.2f}, Kc = {np.round(Kc, 4)}, tauI = {np.round(tI, 2)}")

t_end = 150
sp = [lambda t: 1.0 if t >= 5 else 0.0, 0.0]
dist = lambda t: 0.3 if t >= 80 else 0.0

pids = [PID(Kc[i], tI[i], dt=1.0) for i in range(2)]
t, Y_pi, U_pi = sim.decentralized(MIMO(G, 1.0), pids, t_end, sp, d=dist, Gd=Gd)
t, Y_mpc, U_mpc = simulate_mpc(MIMO(G, 1.0), DMC(G, 1.0, P=40, M=8, lam=0.5), t_end, sp, d=dist, Gd=Gd)
t, Y_c, U_c = simulate_mpc(MIMO(G, 1.0), DMC(G, 1.0, P=40, M=8, lam=0.5, u_min=[-0.15, -0.15],
                                              u_max=[0.15, 0.15]), t_end, sp, d=dist, Gd=Gd)

def score(Y):
    r1 = np.where(t >= 5, 1.0, 0.0)
    return analysis.iae(t, r1 - Y[:, 0]) + analysis.iae(t, Y[:, 1])

for name, Y in (("BLT PI", Y_pi), ("DMC", Y_mpc), ("DMC, |u| <= 0.15", Y_c)):
    print(f"{name:18s} total IAE = {score(Y):6.2f}")

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
styles = (("BLT decentralized PI", Y_pi, U_pi, "#c2571a", "-"),
          ("DMC (unconstrained)", Y_mpc, U_mpc, "#1f5aa6", "-"),
          ("DMC with |u| ≤ 0.15", Y_c, U_c, "#2e8b57", "--"))
for name, Y, U, c, ls in styles:
    axes[0, 0].plot(t, Y[:, 0], color=c, ls=ls, label=name)
    axes[0, 1].plot(t, Y[:, 1], color=c, ls=ls)
    axes[1, 0].step(t, U[:, 0], color=c, ls=ls, where="post")
    axes[1, 1].step(t, U[:, 1], color=c, ls=ls, where="post")
axes[0, 0].set_ylabel("x_D: top composition (mol %)")
axes[0, 1].set_ylabel("x_B: bottom composition (mol %)")
axes[1, 0].set_ylabel("Reflux R (lb/min)")
axes[1, 1].set_ylabel("Steam S (lb/min)")
for ax in axes[1]:
    ax.set_xlabel("Time (min)")
for ax in axes.ravel():
    ax.axvline(80, color="0.6", lw=0.8, ls=":")
    ax.grid(alpha=0.3)
axes[1, 0].axhline(0.15, color="0.5", lw=0.8, ls="--")
axes[0, 0].legend(fontsize=8)
axes[0, 0].set_title("Setpoint +1 at t = 5, feed disturbance at t = 80", fontsize=10)
fig.suptitle("Wood-Berry column: interacting 2×2 control")
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "wood_berry_mpc.png"), dpi=140)
