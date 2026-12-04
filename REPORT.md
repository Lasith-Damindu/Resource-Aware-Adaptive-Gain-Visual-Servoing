# RA-AVS: Resource-Aware Adaptive-Gain Visual Servoing — technical report

**Author:** Lasith Damindu, Department of Electrical and Electronic Engineering, University of Peradeniya
**Status:** simulation study (kinematic simulator + rendered-image detector benchmark). Not yet run in Gazebo or on hardware.

> Evidence labels used below: **numerical** = measured in this repository's simulation runs (no error
> guarantees beyond the stated confidence intervals); **cited** = from prior work, seen only as search
> summaries unless stated. Nothing here is a proof.

## 1. Problem

Image-based visual servoing (IBVS) commands the camera twist $v = -\lambda \hat L^{+} e$. The previous codebase (v1)
tuned the scalar gain $\lambda$ online with Continuous-Action Q-learning (CAQL): a neural critic, a
gradient-ascent action search on every frame, a replay buffer and a background training thread, plus
an ELM-PSO network for the interaction matrix when depth fails. That design spends a lot of compute on a
single scalar, needs PyTorch at run time, and leaves the error caused by a *moving* target to the
feedback gain alone.

Goal of v2: equal or better tracking with as little CPU (and no GPU) as possible.

## 2. Method

Per processed frame (all NumPy, batch-vectorised; `ra_avs/core/controller.py`):

1. **Depth fusion** (`core/depth.py`). Closed-form size-based depth $Z_{size} = f\,s/\ell$ (tag side $s$,
   mean edge length $\ell$ in pixels) is the reference. The median measured depth replaces it when the two
   agree within 30 %, and each point keeps its own measurement only within 15 % of that reference. This
   replaces the ELM-PSO network: no training data, a few arithmetic operations.
2. **Interaction matrix and unit-gain twist** $s = (L^{\top}L + 10^{-9}I)^{-1}L^{\top}e$ (6×6 normal
   equations instead of an SVD pseudo-inverse).
3. **Target-motion estimate.** $m \leftarrow a\,m + (1-a)\left[\frac{\Delta e}{\Delta t} - L\,\frac{1}{\Delta t}\int v_{model}\right]$, where
   $v_{model}$ is a first-order model of the servo lag ($\tau$ = 0.05 s) delayed by the camera latency (1 frame).
   This feed-forward idea is classical (see §6).
4. **Learned gain.** $\lambda = \lambda_{min} + (\lambda_{max}-\lambda_{min})\,\sigma(w^{\top}\phi)$, $\lambda\in[0.05, 5]$ (the v1 range), with 6 features $\phi$:
   bias, $\log_{10}(1+\text{RMS error px})-1$, $\tanh(\text{target speed px/frame}/3)$, depth confidence,
   $\tanh(\text{distance to image border}/100)$, $\tanh(3\cdot\text{scale error})$.
5. **Control law** $v = -\lambda s - k\,L^{+}m$.
6. **Event-triggered processing.** If RMS error < $\varepsilon_e$ px and estimated target speed < $\varepsilon_v$ px/frame,
   the next `max_skip` = 3 frames are not processed (the last command is held). On the robot, a skipped frame
   costs no image conversion, no tag detection and no depth lookup.

**Learned parameters (10):** $w\in\mathbb{R}^6$, $k\in[0,1.5]$, $a\in(0,1)$, $\varepsilon_e\in[0,8]$, $\varepsilon_v\in[0,2]$.

**Training: evolution strategies** (`ra_avs/learn/es.py`). Antithetic OpenAI-ES, 32 candidates per generation,
all evaluated on the same 30 training episodes (common random numbers), centred-rank fitness, Adam (lr 0.08,
σ 0.25), 200 generations, model selection on a fixed validation set. Cost per episode:

$$J = \overline{e_{px}}/10 + 20\cdot\mathbb{1}_{fail}(0.5 + \text{fraction of episode lost}) + 0.02\,\overline{\lVert\Delta v\rVert/\Delta t} + \beta\cdot\text{processed fraction}$$

Two policies: **balanced** ($\beta=0.3$, compute-aware) and **accuracy** ($\beta=0$).

**Detection** (`core/detector.py`). OpenCV `aruco` AprilTag 36h11, searched in a padded region around the
previous corners, with full-frame fallback. The tag centre is the diagonal intersection (exact under perspective).

## 3. Simulator and protocol

`ra_avs/sim/env.py` — a vectorised eye-in-hand kinematic simulator (NumPy, CPU):

* camera 554.3 px focal length, 640×480, 30 fps; AprilTag side 0.04 m, the black border of the tag in this
  repository's Gazebo world (0.05 m plate × 0.80 texture). Desired: 40 px square at the principal point ($Z^{*}$ = 0.554 m);
* servo: direction-preserving speed limit (0.25 m/s, 0.6 rad/s) and first-order lag τ = 0.05 s;
* measurement: 0.5 px pixel noise (1 px in `circle_noisy`), 1-frame latency, depth noise
  $\sigma = \alpha Z + \beta$ with outliers and dropouts per scenario;
* failure = any feature leaves the image or depth < 0.15 m; episodes are 10 s (300 steps).

| Scenario | Target motion | Used for |
|---|---|---|
| static | none | train / val / test |
| circle | 0.10 m circle, 0.2 rad/s (the v1 Gazebo scenario 1) | train / val / test |
| perturbed | radius 0.098 + 0.002 sin 5θ (v1 scenario 2) | train / val / test |
| ship | synthetic sinusoidal 6-DoF relative motion: heave 3–6 cm @0.15–0.3 Hz, sway/surge 1–4 cm, roll/pitch/yaw 0.5–4° @0.08–0.2 Hz | train / val / test |
| circle_noisy | circle + depth outliers 5 %, NaN 2 %, 1 px pixel noise (the v1 noise injector) | train / val / test |
| fast_circle | circle at 0.5–0.7 rad/s | **test only (OOD)** |
| ship_heavy | ship × 2 amplitude | **test only (OOD)** |
| depth_dropout | circle + 30 % NaN, 10 % outliers | **test only (OOD)** |
| latency2 | circle with 2-frame latency (controller assumes 1) | **test only (OOD)** |

The ship scenario is a sinusoidal stand-in, **not** a validated sea-state model.

**Seeds and splits:** ES training episodes (seeds 10 001–10 200), validation (seed 1000, 30 episodes per
training scenario), v1 RL training (seed 20 000, 60 episodes per training scenario), **test (seed 2000, 60
episodes per scenario, all 9 scenarios, 540 episodes)**. Test episodes were never used for training,
tuning or model selection. Every method sees identical test episodes and noise (paired streams).

**Baselines** (all tuned or trained on the same training/validation scenarios):
* fixed gain, $\lambda$ grid-searched on validation (0.5–40), plus $\lambda = 5$ (the v1 upper bound);
* exponential adaptive gain $\lambda(\lVert e\rVert_\infty)$ as in ViSP, 3 parameters grid-searched on validation;
* **v1 CAQL** (exact code of the previous repository, PyTorch), trained online over 300 episodes with the v1
  cadence (1 gradient update / 3 s), evaluated as deployed (keeps learning, exploration noise on);
* **v1 CAQL greedy**: the same trained agent with exploration noise and learning switched off (its best case);
* **v1 Q-learning**, trained online over the same 300 episodes, evaluated as deployed (ε = 0.2, the v1 floor).

A third variant, CAQL with one gradient update per control step, was started but **stopped after 100 of
300 training episodes** because of run time (about 28 ms wall time per control step on the 2-core test
machine). It was not evaluated (`results/baselines_train.json`, key `caql_dense`).

Baselines use the same depth fallback (last valid value per point) and see the same observations.

**Self-checks with failure controls** (`scripts/check_sim.py`): the simulator's image Jacobian matches finite
differences (a sign-flipped column is rejected); IBVS with λ = +1 converges (λ = −1 is rejected); replicated
episodes are identical under equal actions (different actions are rejected).

## 4. Results (numerical; full tables in [results/RESULTS.md](results/RESULTS.md))

All numbers below are copied from `results/summary.json` (rounded to the shown digits). 540 held-out test
episodes per method; brackets are 95 % bootstrap CIs.

### 4.1 Tracking accuracy and command quality (all 9 scenarios)

| Method | Steady-state RMS error [px] | Frames processed | Saturated steps | Command rate |
|---|---|---|---|---|
| **RA-AVS balanced** | **3.27** [3.08, 3.46] | **45.3 %** | 58.2 % | 7.11 |
| RA-AVS accuracy | 3.19 [3.01, 3.38] | 46.7 % | 59.0 % | 7.38 |
| Fixed gain, tuned (λ = 40) | 3.47 [3.27, 3.68] | 100 % | 98.5 % | 18.71 |
| Fixed gain, λ = 5 (v1 bound) | 5.68 [5.38, 6.00] | 100 % | 43.3 % | 14.73 |
| Adaptive exp. gain, tuned | 3.47 [3.26, 3.69] | 100 % | 97.5 % | 18.66 |
| v1 CAQL, as deployed | 39.46 [37.58, 41.40] | 100 % | 1.8 % | 2.66 |
| v1 CAQL, greedy | 34.90 [32.85, 36.98] | 100 % | 2.3 % | 3.21 |
| v1 Q-learning, as deployed | 10.66 [10.10, 11.26] | 100 % | 14.0 % | 9.31 |

Every method succeeded in every test episode except v1 CAQL greedy (99.8 %, one `fast_circle` failure).

**Paired comparison with the tuned fixed gain** (RA-AVS balanced minus fixed gain, px, 60 paired episodes per scenario):

| Scenario | Difference [95 % CI] | RA-AVS better in |
|---|---|---|
| circle | −0.65 [−0.70, −0.59] | 100 % |
| perturbed | −0.67 [−0.72, −0.61] | 100 % |
| circle_noisy | −0.36 [−0.45, −0.26] | 80 % |
| fast_circle (OOD) | −0.97 [−1.07, −0.88] | 98 % |
| latency2 (OOD) | −0.70 [−0.76, −0.64] | 100 % |
| ship_heavy (OOD) | +0.08 [−0.13, 0.29] | 47 % |
| static | +0.18 [0.17, 0.20] | 0 % |
| depth_dropout (OOD) | +0.56 [0.47, 0.67] | 3 % |
| ship | +0.72 [0.60, 0.83] | 5 % |

Settling time on the static scenario (error stays below 3 px): RA-AVS balanced 1.67 s [1.62, 1.73], tuned fixed gain 0.86 s [0.81, 0.91].

### 4.2 Ablations (RA-AVS balanced with one component removed at test time, no retraining)

| Variant | Steady-state RMS error [px] | Frames processed |
|---|---|---|
| full | 3.27 | 45.3 % |
| without target-motion feed-forward | 6.17 | 45.2 % |
| without learned gain (λ = 2.5 constant) | 4.59 | 46.5 % |
| without frame skipping | 2.94 | 100 % |
| without depth fusion (hold last valid depth) | 3.32 | 45.5 % |

The feed-forward term is the largest single contributor. Frame skipping trades 0.33 px of mean error
for 55 % fewer processed frames. Depth fusion matters only where depth is corrupted
(`circle_noisy` 2.62 vs 2.84 px, `depth_dropout` 2.37 vs 2.64 px).

### 4.3 Compute (one robot, `x86_64`, 2 vCPU, Python 3.13, single process per method)

| Method | Controller CPU per step [µs] | Peak memory [MB] | Parameters |
|---|---|---|---|
| RA-AVS balanced | 101.5 | 39 | 10 |
| RA-AVS accuracy | 78.2 | 39 | 10 |
| Fixed gain | 57.2 | 38 | 1 |
| v1 CAQL, as deployed (incl. online updates) | 7662.7 | 685 | 2625 (critic) |
| v1 Q-learning | 72.1 | 50 | 117 940 (table entries) |

Tag detection on rendered 640×480 frames (OpenCV 5.0.0, one thread, 1200 frames): full-frame median
2.45 ms, ROI tracking 0.38 ms (6.5× faster), detection rate 100 % for both, identical corner error
(median 0.64 px).

**End-to-end, real detector in the loop** (detection + control per frame; only 4 episodes, circle × 2 + ship × 2,
so the accuracy column has little statistical weight):

| Pipeline | CPU per frame [µs] | Frames with detection | Steady-state RMS [px] |
|---|---|---|---|
| RA-AVS balanced (ROI, event-triggered) | **345** | 31.7 % | 2.36 |
| Fixed gain λ = 40, ROI detection | 686 | 100 % | 1.71 |
| Fixed gain λ = 40, full-frame detection | 2924 | 100 % | 1.50 |
| RA-AVS every frame, full-frame detection | 2981 | 100 % | 1.82 |
| v1 pipeline (CAQL greedy, full-frame detection) | 10701 | 100 % | 29.67 |

**Training cost:** each RA-AVS policy took about 257 CPU-seconds (255.0 and 257.5 s) for 57.6 million
simulated control steps, on CPU. v1 CAQL took 491.3 CPU-seconds for 90 000 steps (998 gradient updates).
No GPU was used or needed by any method in this study.

## 5. Findings

1. **Compute.** Detection plus control costs 345 µs per frame for RA-AVS, versus 10 701 µs for the v1 pipeline
   (31× less) and 2924 µs for a full-frame fixed-gain controller (8.5× less). Most of the saving comes from ROI
   detection (6.5×) and from skipping detection on about half the frames; the controller itself costs about the
   same as a fixed gain (~0.1 ms) and about 75× less than v1 CAQL. Run-time memory is 39 MB instead of 685 MB
   because PyTorch is no longer loaded.
2. **Accuracy is comparable to a well-tuned fixed gain, not uniformly better.** Overall steady-state error
   3.27 px vs 3.47 px (CIs overlap). RA-AVS is better on moving targets with known-like motion (circle,
   perturbed, fast circle, 2-frame latency) and worse on the static target, the ship scenario and heavy depth
   dropout. It converges about twice as slowly on a static target (1.67 s vs 0.86 s) because its gain is
   bounded by 5 and it skips frames near the goal.
3. **Smoother commands.** The tuned fixed gain only wins by driving the servo at its speed limit 98.5 % of the
   time; RA-AVS saturates 58.2 % of steps and its command rate is 2.6× lower (7.11 vs 18.71). In this
   kinematic simulator saturation is free; on a real arm it means jerkier motion.
4. **Why v1 CAQL tracks poorly here.** The v1 reward is −(0.6‖e‖² + 0.1‖ė‖²) with ė = L v. Because ‖ė‖
   grows with the gain, the *immediate* reward is highest for the smallest gain (for one test state: −0.0127
   at λ = 0.05 versus −0.0656 at λ = 5), and the trained critic picks low gains (median 0.62 on the circle
   scenario). With only 998 gradient updates it also learns slowly. A different reward or much more training
   might change this; that was not tested.
5. **Maritime-style disturbance.** On the synthetic ship-motion scenario RA-AVS stays stable (100 % success,
   3.55 px) but a saturating high-gain controller tracks better (2.83 px). Motion with a stronger periodic
   component, or a richer motion model in the estimator, would be the next thing to try.

## 6. Related work (access: search-result summaries only, 2026-12-03; papers not read in full)

Each component has precedents: event-based / event-triggered visual servoing (e.g. García et al., 2013;
Lin et al., "Event-Triggered Image-Based Visual Servoing with Prescribed Performance"); reinforcement-learning
tuning of the IBVS gain (e.g. Shi et al., 2018, Q-learning; Shi et al., *Information Sciences* 2019); and
estimation / feed-forward compensation of target motion (Chaumette & Santos, 1993; Bensalah & Chaumette, 1995;
Chaumette, Hutchinson & Corke, *Handbook of Robotics*, 2016). Searches for "event-triggered image-based visual
servoing", "reinforcement learning adaptive gain image-based visual servoing" and "visual servoing moving target
feedforward compensation" were run; only search summaries were seen and no paper was read in full.
**No novelty is claimed** for the components or for their combination; a proper literature review is needed
before any such claim.

## 7. Limitations

* **Simulation only.** The kinematic simulator has no robot dynamics, joint limits, image rendering inside the
  control loop (except the 4-episode pipeline benchmark), lighting or occlusion. Nothing has been run in
  Gazebo or on hardware yet; the ROS 2 node was exercised only with stubbed ROS interfaces.
* The ship scenario is a sinusoidal stand-in, not a sea-state model.
* The servo lag (τ = 0.05 s) and 1-frame latency assumed by the motion estimator match the simulator; on a real
  system they must be identified. The `latency2` test (2 frames, controller assumes 1) is the only mismatch tested.
* ES training of the balanced policy was still improving at its last generation (200 of 200).
* Timings come from a shared 2-vCPU cloud VM and vary between runs by roughly ±20 %; ratios are more reliable
  than absolute values.
* The v1 dense-update CAQL variant was stopped and not evaluated (§3).
* The two ROS-level benchmarks use rendered frames with a synthetic background, not camera images.

## 8. Reproduction

```bash
./reproduce.sh                 # full study, ~2 h on 2 cores (v1 CAQL evaluation dominates)
SKIP_RL=1 ./reproduce.sh       # without the PyTorch baselines
```

## 9. Disclosure

The code, experiments and this report were produced with an AI assistant (Claude, Anthropic) under the
author's direction; the author is responsible for the content. Checks in this repository were written and run
in the same session that wrote the code; no separate or external review has been done.
