# process-control-lab

[![tests](https://github.com/AryaSheth100/process-control-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/AryaSheth100/process-control-lab/actions/workflows/tests.yml)

A process control toolkit in Python, built from the ground up: exact discrete-time simulation of transfer functions with dead time, an industrial PID controller, seven tuning rules, step-test and relay identification, frequency-domain robustness analysis, cascade / Smith predictor / feedforward structures, multivariable interaction analysis with **BLT tuning**, and a constrained **Dynamic Matrix Control (MPC)** controller, demonstrated on the Wood-Berry distillation column.

![Wood-Berry column under PI and MPC](docs/wood_berry_mpc.png)

```text
$ python examples/wood_berry_mpc.py
RGA:
 [[ 2.009 -1.009]
 [-1.009  2.009]]
Niederlinski index: 0.498
BLT tuning: F = 2.54, Kc = [ 0.375  -0.0754], tauI = [ 8.29 23.61]
BLT PI             total IAE =  43.55
DMC                total IAE =  12.63
DMC, |u| <= 0.15   total IAE =  34.18
```

The BLT settings match those published by Luyben (1986) for this column, which the test suite checks.

## Features

- **Models**: `TF` transfer functions with dead time; exact zero-order-hold discretization (fractional dead time included); MIMO plants; the Wood-Berry column
- **PID**: ISA form with setpoint weighting, filtered derivative on measurement, output and rate limits, back-calculation anti-windup, bumpless transfer; lead-lag blocks for feedforward
- **Tuning**: Ziegler-Nichols (open and closed loop), Cohen-Coon, IMC-PID, Skogestad SIMC, Tyreus-Luyben, Luyben's BLT for multiloop systems
- **Identification**: least-squares FOPDT fit to step tests, Smith two-point method, Åström-Hägglund relay auto-tuning
- **Analysis**: overshoot, rise and settling time, IAE/ISE/ITAE; gain and phase margins, maximum sensitivity Ms; RGA, Niederlinski index, biggest log modulus
- **Control structures**: single loop, cascade, Smith predictor, feedforward, decentralized MIMO
- **MPC**: Dynamic Matrix Control with prediction and control horizons, move suppression, output weights, input and move-size constraints (QP), offset-free disturbance rejection

## Usage

```bash
pip install numpy scipy matplotlib pytest
python -m pytest -q                       # 16 tests
python examples/tuning_comparison.py      # docs/tuning_comparison.png
python examples/advanced_structures.py    # docs/advanced_control.png
python examples/wood_berry_mpc.py         # docs/wood_berry_mpc.png
```

```python
from pcl import TF, PID, sim, analysis
from pcl.tuning import simc

G = TF.fopdt(K=2.0, tau=10.0, theta=3.3)
Kc, tauI, _ = simc(2.0, 10.0, 3.3)
t, y, u, r = sim.feedback(G, PID(Kc, tauI, dt=0.05, u_min=0, u_max=2), t_end=100, sp=1.0)
analysis.step_metrics(t, y, 1.0)            # overshoot, rise/settling time, IAE...
```

## How it works

### Exact simulation with dead time (`models.py`)

Each transfer function is turned into a state-space model and discretized with a **zero-order hold** at the controller's sample time. A digital controller holds its output constant between samples, so this is exact rather than an approximation. Dead time is a buffer of past inputs. When the dead time isn't a whole number of samples, the plant sees the older input for part of the sample period and the newer input for the rest; the two pieces come from two matrix exponentials. The tests check the discrete step response against the analytic one to 10⁻¹² for several sample times.

### PID the way plants run it (`pid.py`)

Textbook PID breaks in practice in three ways, and the controller handles all three:

- **Derivative kick.** With derivative on the *measurement* (c = 0), a setpoint step doesn't send a spike to the valve. The derivative is also low-pass filtered so it doesn't amplify sensor noise.
- **Integral windup.** When the valve saturates, the error keeps integrating and the loop overshoots badly once it comes off the limit. Back-calculation feeds the difference between the requested and the actual output back into the integrator. In panel (a) below this cuts the overshoot from 22% to 5%.
- **Bumpless transfer** when switching from manual to automatic.

### Tuning and identification (`tuning.py`, `identify.py`)

```text
rule                             Kc   tauI   tauD overshoot  IAE sp IAE load    Ms     PM
Ziegler-Nichols PID           1.818   6.60   1.65     50.7%    7.98     2.06  3.91  45.9°
Cohen-Coon PID                2.145   7.17   1.13     74.9%    9.57     2.01  4.29  30.3°
Tyreus-Luyben PID (relay)     1.017  25.74   1.86      0.0%   11.40     9.50  1.91  91.4°
IMC PID (λ = θ)               1.177  11.65   1.42      4.3%    6.21     4.93  1.86  68.8°
SIMC PI (τc = θ)              0.758  10.00   0.00      4.3%    7.15     6.57  1.59  61.4°
```

The table shows the usual trade-off. Ziegler-Nichols and Cohen-Coon reject load disturbances fastest, but with a maximum sensitivity Ms near 4 they are close to instability (a robust loop has Ms below 2). IMC and SIMC give up some disturbance rejection for a large robustness margin.

The **relay test** replaces the controller with an on/off relay, which forces the loop into a limit cycle at the ultimate frequency. The describing function of the relay then gives `Ku = 4d/(πa)`. On this process it gets the ultimate period within 1% and underestimates Ku by about 17%, a known limitation of the describing-function approximation for processes with lag.

### Control structures (`sim.py`)

![Advanced control structures](docs/advanced_control.png)

- **Cascade (b).** A fast inner loop on a secondary measurement (e.g. jacket temperature) cancels disturbances before they reach the primary variable. IAE drops by a factor of 7.
- **Smith predictor (c).** The controller acts on an undelayed model of the process plus the model–plant mismatch, so it can be tuned as if the dead time weren't there. With a perfect model the closed-loop response is exactly the dead-time-free response shifted in time; the tests check this to 10⁻⁹. The dashed line shows the catch: with a 20% model error it starts to oscillate.
- **Feedforward (d).** The ideal feedforward is `−G_d/G_p`, here a lead-lag. With an exact model it cancels the measured disturbance completely; a static gain alone gets about two-thirds of the benefit.

### Multivariable control (`analysis.py`, `mpc.py`)

The **Wood-Berry column** has two outputs (top and bottom compositions) and two inputs (reflux and steam), and each input moves both outputs.

- The **relative gain array** has λ₁₁ = 2.01. Pairing reflux with top composition is right, but the loops interact strongly, since λ is well above 1.
- **BLT tuning** starts from Ziegler-Nichols settings for each loop alone, then detunes all of them by a common factor F until the biggest log modulus, `L_cm = 20 log|W/(1+W)|` with `W = −1 + det(I + G·G_c)`, peaks at 2N = 4 dB. The result, F = 2.54, matches Luyben's published value.
- **Dynamic Matrix Control** predicts both outputs over a 40-minute horizon using the step-response coefficients of all four transfer functions, then picks the next 8 moves of *both* inputs together to minimize tracking error plus a move penalty. An output-bias estimate `d = y_meas − y_model` makes it offset-free. Because it coordinates both inputs, DMC moves the top composition while barely disturbing the bottom one, which decentralized PI can't do. Total IAE drops from 43.6 to 12.6.
- With **input constraints** |u| ≤ 0.15 the setpoint is no longer reachable: it would need a reflux of 0.157. The QP finds the best compromise inside the limits instead of winding up.

## Validation

| Test | Check |
|---|---|
| ZOH discretization | FOPDT and SOPDT step responses exact to 1e-12, including fractional dead time |
| Ultimate gain | `Ku·|G(jω_u)| = 1`; closed loop decays at 0.9 Ku and grows at 1.1 Ku |
| Margins | P-control at Ku/2 gives a gain margin of exactly 2 |
| Relay auto-tune | Pu within 2%, Ku within the describing-function error band |
| PID | zero offset for load steps; anti-windup cuts overshoot; no derivative kick |
| Identification | FOPDT fit recovers K, τ, θ from noisy step data |
| Smith predictor | equals the delay-free loop shifted by θ |
| Feedforward | lead-lag cancels > 90% of a measured disturbance |
| Wood-Berry | RGA λ₁₁ = 2.009; BLT reproduces Luyben (1986) |
| DMC | offset-free with disturbances; never violates input bounds |

## Project layout

```
pcl/
  models.py     transfer functions, exact discretization, MIMO, Wood-Berry
  pid.py        PID with anti-windup and setpoint weighting; lead-lag
  tuning.py     tuning rules, ultimate gain, BLT
  identify.py   step-test fitting, relay auto-tuning
  analysis.py   time-domain metrics, margins, RGA, Niederlinski, log modulus
  sim.py        feedback, cascade, Smith predictor, decentralized MIMO
  mpc.py        Dynamic Matrix Control
examples/  tests/  docs/
```

## References

- R. K. Wood and M. W. Berry, "Terminal composition control of a binary distillation column," *Chem. Eng. Sci.* 28 (1973) 1707–1717.
- W. L. Luyben, "Simple method for tuning SISO controllers in multivariable systems," *Ind. Eng. Chem. Process Des. Dev.* 25 (1986) 654–660.
- S. Skogestad, "Simple analytic rules for model reduction and PID controller tuning," *J. Process Control* 13 (2003) 291–309.
- C. R. Cutler and B. L. Ramaker, "Dynamic Matrix Control: a computer control algorithm," *Joint Automatic Control Conference* (1980).
- K. J. Åström and T. Hägglund, *Advanced PID Control*, ISA (2006).
- D. E. Seborg, T. F. Edgar, D. A. Mellichamp, *Process Dynamics and Control*, Wiley.
