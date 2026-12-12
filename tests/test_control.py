import numpy as np
import pytest

from pcl import TF, DiscreteTF, MIMO, PID, LeadLag, DMC, simulate_mpc, wood_berry, sim
from pcl import analysis, identify
from pcl.tuning import ultimate_fopdt, blt, simc, imc_pid


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("dt", [1.0, 0.7, 0.25])
def test_fopdt_discretization_is_exact_with_fractional_delay(dt):
    G = TF.fopdt(2.0, 10.0, 3.3)
    d = DiscreteTF(G, dt)
    y = [d.output()] + [d.step(1.0) for _ in range(60)]
    t = np.arange(61) * dt
    exact = np.where(t > 3.3, 2 * (1 - np.exp(-(t - 3.3) / 10)), 0.0)
    np.testing.assert_allclose(y, exact, atol=1e-12)


def test_sopdt_step_response():
    K, t1, t2 = 1.5, 8.0, 3.0
    d = DiscreteTF(TF.sopdt(K, t1, t2), 0.5)
    y = np.array([d.output()] + [d.step(1.0) for _ in range(80)])
    t = np.arange(81) * 0.5
    exact = K * (1 - (t1 * np.exp(-t / t1) - t2 * np.exp(-t / t2)) / (t1 - t2))
    np.testing.assert_allclose(y, exact, atol=1e-12)


# --------------------------------------------------------- ultimate gain
def test_ultimate_gain_is_the_stability_limit():
    K, tau, theta = 2.0, 10.0, 3.3
    Ku, Pu = ultimate_fopdt(K, tau, theta)
    w = 2 * np.pi / Pu
    G = TF.fopdt(K, tau, theta)
    assert abs(Ku * G.freq(w)) == pytest.approx(1.0, rel=1e-9)

    def tail_amplitude(Kc):
        _, y, _, _ = sim.feedback(G, PID(Kc, dt=0.02), 300.0, sp=1.0)
        return np.ptp(y[-2000:])
    assert tail_amplitude(0.9 * Ku) < 0.02
    assert tail_amplitude(1.1 * Ku) > 1.0


def test_gain_margin_of_half_ultimate_gain_is_two():
    G = TF.fopdt(2.0, 10.0, 3.3)
    Ku, _ = ultimate_fopdt(2.0, 10.0, 3.3)
    w = np.logspace(-3, 1, 20000)
    m = analysis.margins(0.5 * Ku * G.freq(w), w)
    assert m["GM"] == pytest.approx(2.0, rel=1e-3)


def test_relay_autotune():
    G = TF.fopdt(2.0, 10.0, 3.3)
    Ku, Pu = ultimate_fopdt(2.0, 10.0, 3.3)
    r = identify.relay_autotune(DiscreteTF(G, 0.05), d=1.0, t_end=300)
    assert r.Pu == pytest.approx(Pu, rel=0.02)
    # the describing-function approximation underestimates Ku for FOPDT
    assert 0.75 * Ku < r.Ku < 1.05 * Ku


# --------------------------------------------------------------------- PID
def test_pi_rejects_step_disturbance_without_offset():
    Gp, Gd = TF.fopdt(1.0, 5.0, 1.0), TF.fopdt(0.8, 8.0, 2.0)
    Kc, tI, _ = simc(1.0, 5.0, 1.0)
    _, y, _, _ = sim.feedback(Gp, PID(Kc, tI, dt=0.1), 100.0, sp=0.0, d=1.0, Gd=Gd)
    assert abs(y[-1]) < 1e-4


def test_anti_windup_limits_overshoot():
    G = TF.fopdt(1.0, 10.0, 1.0)
    common = dict(dt=0.1, u_min=0.0, u_max=1.5)
    _, y_aw, _, _ = sim.feedback(G, PID(2.0, 5.0, anti_windup=True, **common), 150, sp=1.2)
    _, y_nw, _, _ = sim.feedback(G, PID(2.0, 5.0, anti_windup=False, **common), 150, sp=1.2)
    assert y_aw.max() < y_nw.max() - 0.05


def test_derivative_on_measurement_has_no_kick():
    pid = PID(1.0, 10.0, 2.0, dt=0.1, b=1.0, c=0.0)
    pid.update(0.0, 0.0)
    u = pid.update(1.0, 0.0)                 # setpoint step, measurement unchanged
    assert u == pytest.approx(1.0, abs=1e-12)   # proportional kick only, no derivative spike


def test_fopdt_fit_from_noisy_step_test():
    t = np.arange(0, 80, 0.5)
    rng = np.random.default_rng(3)
    y = identify.fopdt_step(t, 3.0, 12.0, 4.0, du=2.0) + rng.normal(0, 0.05, t.size)
    K, tau, theta = identify.fit_fopdt(t, y, du=2.0, y0=0.0)
    assert K == pytest.approx(3.0, rel=0.02)
    assert tau == pytest.approx(12.0, rel=0.05)
    assert theta == pytest.approx(4.0, abs=0.3)


def test_smith_predictor_removes_dead_time_from_the_loop():
    """With a perfect model the Smith-predictor response equals the
    dead-time-free loop's response, shifted by the dead time."""
    dt, theta = 0.1, 5.0
    Gp = TF.fopdt(1.0, 4.0, theta)
    Kc, tI = 2.0, 4.0
    t, y_sp, _ = sim.smith_predictor(Gp, Gp, PID(Kc, tI, dt=dt), 60.0)
    _, y_nd, _, _ = sim.feedback(TF.fopdt(1.0, 4.0, 0.0), PID(Kc, tI, dt=dt), 60.0)
    shift = int(round(theta / dt))
    np.testing.assert_allclose(y_sp[shift:], y_nd[:-shift], atol=1e-9)


def test_feedforward_cancels_measured_disturbance():
    dt = 0.1
    Gp, Gd = TF.fopdt(2.0, 5.0, 1.0), TF.fopdt(1.0, 8.0, 1.0)
    # ideal feedforward  -Gd/Gp = -(1/2) (5s+1)/(8s+1), same dead time
    ff = LeadLag(-0.5, 5.0, 8.0, dt)
    _, y_ff, _, _ = sim.feedback(Gp, PID(0.5, 5.0, dt=dt), 60, sp=0.0, d=1.0, Gd=Gd, ff=ff)
    _, y_fb, _, _ = sim.feedback(Gp, PID(0.5, 5.0, dt=dt), 60, sp=0.0, d=1.0, Gd=Gd)
    assert np.max(np.abs(y_ff)) < 0.1 * np.max(np.abs(y_fb))


# -------------------------------------------------------------------- MIMO
def test_wood_berry_rga_and_niederlinski():
    G, _ = wood_berry()
    K = MIMO(G, 1.0).gain()
    L = analysis.rga(K)
    assert L[0, 0] == pytest.approx(2.009, abs=1e-3)
    np.testing.assert_allclose(L.sum(axis=0), 1.0)
    assert analysis.niederlinski(K) > 0


def test_blt_reproduces_luyben():
    """Luyben (1986) reports Kc = 0.375, -0.075 and tauI = 8.29, 23.6 for Wood-Berry."""
    G, _ = wood_berry()
    Kc, tI, F = blt(G)
    np.testing.assert_allclose(Kc, [0.375, -0.075], atol=2e-3)
    np.testing.assert_allclose(tI, [8.29, 23.6], atol=0.05)


def test_dmc_is_offset_free_and_respects_constraints():
    G, Gd = wood_berry()
    ctrl = DMC(G, 1.0, P=40, M=8, lam=0.5)
    _, Y, _ = simulate_mpc(MIMO(G, 1.0), ctrl, 200, sp=[1.0, 0.0], d=0.3, Gd=Gd)
    np.testing.assert_allclose(Y[-1], [1.0, 0.0], atol=1e-3)
    ctrl = DMC(G, 1.0, P=40, M=8, lam=0.5, u_min=[-0.15, -0.15], u_max=[0.15, 0.15])
    _, _, U = simulate_mpc(MIMO(G, 1.0), ctrl, 100, sp=[1.0, 0.0])
    assert U.max() <= 0.15 + 1e-9 and U.min() >= -0.15 - 1e-9
