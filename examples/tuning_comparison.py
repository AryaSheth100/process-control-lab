"""Compare PID tuning rules on an FOPDT process: setpoint step, then load disturbance."""
import _common  # noqa: F401
import os

import matplotlib.pyplot as plt
import numpy as np

from pcl import PID, TF, DiscreteTF, analysis, identify, sim
from pcl.tuning import cohen_coon, imc_pid, simc, tyreus_luyben, ultimate_fopdt, ziegler_nichols_open

K, tau, theta = 2.0, 10.0, 3.3
Gp = TF.fopdt(K, tau, theta)
Gd = TF.fopdt(1.0, 10.0, 3.3)          # load disturbance entering at the process input
dt, t_end = 0.05, 120.0
sp = lambda t: 1.0
load = lambda t: 1.0 if t >= 60 else 0.0

# Identify the process from a relay test, as you would on a real plant
relay = identify.relay_autotune(DiscreteTF(Gp, dt), d=1.0, t_end=300)
Ku_true, Pu_true = ultimate_fopdt(K, tau, theta)
print(f"relay test: Ku = {relay.Ku:.3f} (exact {Ku_true:.3f}), Pu = {relay.Pu:.2f} (exact {Pu_true:.2f})")

rules = {
    "Ziegler-Nichols PID": ziegler_nichols_open(K, tau, theta, "PID"),
    "Cohen-Coon PID": cohen_coon(K, tau, theta, "PID"),
    "Tyreus-Luyben PID (relay)": tyreus_luyben(relay.Ku, relay.Pu, "PID"),
    "IMC PID (λ = θ)": imc_pid(K, tau, theta),
    "SIMC PI (τc = θ)": simc(K, tau, theta),
}
w = np.logspace(-3, 1, 4000)
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
print(f"\n{'rule':28s} {'Kc':>6s} {'tauI':>6s} {'tauD':>6s} {'overshoot':>9s} {'IAE sp':>7s} "
      f"{'IAE load':>8s} {'Ms':>5s} {'PM':>6s}")
for name, (Kc, tI, tD) in rules.items():
    pid = PID(Kc, tI, tD, dt=dt, b=1.0, c=0.0)
    t, y, u, r = sim.feedback(Gp, pid, t_end, sp=sp, d=load, Gd=Gd)
    m = analysis.step_metrics(t[t < 60], y[t < 60], 1.0)
    iae_load = analysis.iae(t[t >= 60], 1.0 - y[t >= 60])
    L = analysis.pid_freq(Kc, tI, tD, w) * Gp.freq(w)
    mg = analysis.margins(L, w)
    print(f"{name:28s} {Kc:6.3f} {tI:6.2f} {tD:6.2f} {m['overshoot_%']:8.1f}% {m['IAE']:7.2f} "
          f"{iae_load:8.2f} {mg['Ms']:5.2f} {mg['PM_deg']:5.1f}°")
    axes[0].plot(t, y, label=name)
    axes[1].plot(t, u, label=name)
axes[0].axhline(1.0, color="k", lw=0.8, ls=":")
axes[0].axvline(60, color="0.6", lw=0.8, ls="--")
axes[0].text(61, 0.15, "load disturbance", fontsize=8, color="0.4")
axes[0].set_ylabel("Controlled variable y")
axes[1].set_ylabel("Controller output u")
axes[1].set_xlabel("Time")
axes[0].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.3)
fig.suptitle(f"Tuning rules on  {K} e^(-{theta}s) / ({tau}s + 1)")
fig.tight_layout()
fig.savefig(os.path.join(_common.DOCS, "tuning_comparison.png"), dpi=140)
