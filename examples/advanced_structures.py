"""Anti-windup, cascade, Smith predictor and feedforward, each against the plain loop."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt
import numpy as np

from pcl import PID, TF, LeadLag, analysis, sim
from pcl.tuning import simc

dt = 0.05
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
C1, C2 = "#c2571a", "#1f5aa6"

# (a) anti-windup ------------------------------------------------------
ax = axes[0, 0]
G = TF.fopdt(1.0, 10.0, 1.0)
for aw, c, lab in ((False, C1, "no anti-windup"), (True, C2, "back-calculation anti-windup")):
    t, y, u, _ = sim.feedback(G, PID(2.0, 5.0, dt=dt, u_min=0, u_max=1.5, anti_windup=aw), 120, sp=1.2)
    ax.plot(t, y, color=c, label=f"{lab} (overshoot {100 * (y.max() / 1.2 - 1):.0f}%)")
    ax.plot(t, u, color=c, ls=":", lw=1)
ax.axhline(1.2, color="k", lw=0.8, ls=":")
ax.set_title("(a) Valve saturation and integral windup")
ax.set_xlabel("Time")
ax.set_ylabel("y (solid), u (dotted, limit 1.5)")

# (b) cascade ------------------------------------------------------------
ax = axes[0, 1]
G_in, G_out = TF.fopdt(2.0, 3.0, 0.5), TF.fopdt(1.0, 10.0, 2.0)
Gd_in = TF.fopdt(1.0, 3.0, 0.5)            # e.g. coolant supply-temperature upset
d = lambda t: 1.0 if t >= 5 else 0.0
Kci, tIi, _ = simc(2.0, 3.0, 0.5, tau_c=0.5)
Kco, tIo, _ = simc(1.0, 10.0, 2.0 + 0.5 + 1.0)    # outer sees the closed inner loop as extra lag
t, y1, _, _ = sim.cascade(G_out, G_in, PID(Kco, tIo, dt=dt), PID(Kci, tIi, dt=dt), 80, sp=0.0,
                          d_inner=d, Gd_inner=Gd_in)
# single loop on the series process 2 e^{-2.5 s} / ((10 s + 1)(3 s + 1))
G_ser = TF([2.0], np.polymul([10, 1], [3, 1]), 2.5)
Gd_ser = TF([1.0], np.polymul([10, 1], [3, 1]), 2.5)
Kc, tI, tD = simc(2.0, 10.0, 2.5, tau2=3.0)
t2, ys, _, _ = sim.feedback(G_ser, PID(Kc, tI, tD, dt=dt), 80, sp=0.0, d=d, Gd=Gd_ser)
ax.plot(t2, ys, color=C1, label=f"single loop PID (IAE {analysis.iae(t2, ys):.2f})")
ax.plot(t, y1, color=C2, label=f"cascade PI/PI (IAE {analysis.iae(t, y1):.2f})")
ax.set_title("(b) Cascade control: disturbance in the inner loop")
ax.set_xlabel("Time")
ax.set_ylabel("Primary variable")

# (c) Smith predictor --------------------------------------------------
ax = axes[1, 0]
Gp = TF.fopdt(1.0, 3.0, 10.0)
sp = lambda t: 1.0
load = lambda t: 0.5 if t >= 60 else 0.0
Gd = TF.fopdt(1.0, 3.0, 10.0)
Kc, tI, _ = simc(1.0, 3.0, 10.0)
t, y_pi, _, _ = sim.feedback(Gp, PID(Kc, tI, dt=dt), 120, sp=sp, d=load, Gd=Gd)
t, y_sm, _ = sim.smith_predictor(Gp, Gp, PID(1.5, 3.0, dt=dt), 120, sp=sp, d=load, Gd=Gd)
Gm = TF.fopdt(1.2, 3.6, 11.0)             # 20% / 20% / 10% model error
t, y_sm2, _ = sim.smith_predictor(Gp, Gm, PID(1.5, 3.0, dt=dt), 120, sp=sp, d=load, Gd=Gd)
ax.plot(t, y_pi, color=C1, label=f"PI, SIMC tuning (IAE {analysis.iae(t, 1 - y_pi):.1f})")
ax.plot(t, y_sm, color=C2, label=f"Smith predictor, exact model (IAE {analysis.iae(t, 1 - y_sm):.1f})")
ax.plot(t, y_sm2, color="#2e8b57", ls="--", label=f"Smith predictor, model error (IAE {analysis.iae(t, 1 - y_sm2):.1f})")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_title("(c) Dead-time dominant process (θ/τ = 3.3)")
ax.set_xlabel("Time")
ax.set_ylabel("y")

# (d) feedforward ------------------------------------------------------
ax = axes[1, 1]
Gp, Gd = TF.fopdt(2.0, 5.0, 1.0), TF.fopdt(1.0, 8.0, 1.0)
d = lambda t: 1.0 if t >= 5 else 0.0
Kc, tI, _ = simc(2.0, 5.0, 1.0)
t, y_fb, _, _ = sim.feedback(Gp, PID(Kc, tI, dt=dt), 60, sp=0.0, d=d, Gd=Gd)
t, y_st, _, _ = sim.feedback(Gp, PID(Kc, tI, dt=dt), 60, sp=0.0, d=d, Gd=Gd, ff=LeadLag(-0.5, 0, 0, dt))
t, y_ll, _, _ = sim.feedback(Gp, PID(Kc, tI, dt=dt), 60, sp=0.0, d=d, Gd=Gd, ff=LeadLag(-0.5, 5.0, 8.0, dt))
ax.plot(t, y_fb, color=C1, label=f"feedback only (IAE {analysis.iae(t, y_fb):.2f})")
ax.plot(t, y_st, color="#2e8b57", label=f"+ static feedforward (IAE {analysis.iae(t, y_st):.2f})")
ax.plot(t, y_ll, color=C2, label=f"+ lead-lag feedforward (IAE {analysis.iae(t, y_ll):.3f})")
ax.set_title("(d) Feedforward on a measured disturbance")
ax.set_xlabel("Time")
ax.set_ylabel("y")

for ax in axes.ravel():
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "advanced_control.png"), dpi=140)
print("saved docs/advanced_control.png")
