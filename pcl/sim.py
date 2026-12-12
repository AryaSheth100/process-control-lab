"""Closed-loop simulations for common control structures.

All loops run at the controller sample time dt with exact ZOH process
models, so dead time and sampling effects are represented faithfully.
"""

import numpy as np

from .models import DiscreteTF


def _signal(f, t):
    return f(t) if callable(f) else float(f)


def feedback(Gp, pid, t_end, sp=1.0, d=0.0, Gd=None, noise=0.0, ff=None, seed=0):
    """Single loop:  y = Gp u + Gd d.  Optional feedforward ff(d) -> du."""
    dt = pid.dt
    n = int(round(t_end / dt))
    proc = DiscreteTF(Gp, dt)
    dist = DiscreteTF(Gd, dt) if Gd is not None else None
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    y, u, r = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        dk = _signal(d, t[k])
        y[k] = proc.output() + (dist.output() if dist else 0.0)
        r[k] = _signal(sp, t[k])
        ymeas = y[k] + noise * rng.standard_normal()
        u[k] = pid.update(r[k], ymeas, ff.update(dk) if ff else 0.0)
        proc.step(u[k])
        if dist:
            dist.step(dk)
    return t, y, u, r


def cascade(G_outer, G_inner, outer, inner, t_end, sp=1.0, d_inner=0.0, Gd_inner=None):
    """Cascade: the outer controller sets the setpoint of the inner loop.

    y2 = G_inner u + Gd_inner d  (secondary measurement, e.g. jacket temperature)
    y1 = G_outer y2              (primary, e.g. reactor temperature)
    """
    dt = inner.dt
    n = int(round(t_end / dt))
    pin, pout = DiscreteTF(G_inner, dt), DiscreteTF(G_outer, dt)
    dist = DiscreteTF(Gd_inner, dt) if Gd_inner is not None else None
    t = np.arange(n) * dt
    y1, y2, u = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        y2[k] = pin.output() + (dist.output() if dist else 0.0)
        y1[k] = pout.output()
        r2 = outer.update(_signal(sp, t[k]), y1[k])
        u[k] = inner.update(r2, y2[k])
        pin.step(u[k])
        if dist:
            dist.step(_signal(d_inner, t[k]))
        pout.step(y2[k])
    return t, y1, y2, u


def smith_predictor(Gp, Gm, pid, t_end, sp=1.0, d=0.0, Gd=None):
    """Smith predictor: the controller sees the *undelayed* model output plus the
    model mismatch, so it can be tuned as if there were no dead time.

        y_fb = y + Gm_nodelay u - Gm u
    """
    dt = pid.dt
    n = int(round(t_end / dt))
    proc = DiscreteTF(Gp, dt)
    m_delay = DiscreteTF(Gm, dt)
    m_fast = DiscreteTF(type(Gm)(Gm.num, Gm.den, 0.0), dt)
    dist = DiscreteTF(Gd, dt) if Gd is not None else None
    t = np.arange(n) * dt
    y, u = np.zeros(n), np.zeros(n)
    for k in range(n):
        y[k] = proc.output() + (dist.output() if dist else 0.0)
        y_fb = y[k] + m_fast.output() - m_delay.output()
        u[k] = pid.update(_signal(sp, t[k]), y_fb)
        for p in (proc, m_delay, m_fast):
            p.step(u[k])
        if dist:
            dist.step(_signal(d, t[k]))
    return t, y, u


def decentralized(plant, pids, t_end, sp, d=0.0, Gd=None):
    """MIMO plant (pcl.models.MIMO) under diagonal PID control (loop i: u_i -> y_i)."""
    dt = plant.dt
    n = int(round(t_end / dt))
    plant.reset()
    dists = [DiscreteTF(g, dt) for g in Gd] if Gd is not None else None
    t = np.arange(n) * dt
    Y, U = np.zeros((n, plant.ny)), np.zeros((n, plant.nu))
    for k in range(n):
        Y[k] = plant.output() + (np.array([g.output() for g in dists]) if dists else 0.0)
        r = np.array([_signal(s, t[k]) for s in sp])
        U[k] = [pids[i].update(r[i], Y[k, i]) for i in range(plant.nu)]
        plant.step(U[k])
        if dists:
            for g in dists:
                g.step(_signal(d, t[k]))
    return t, Y, U
