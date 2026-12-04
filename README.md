# RA-AVS — Resource-Aware Adaptive-Gain Visual Servoing

**Learned-gain image-based visual servoing (IBVS) that runs on a few hundred microseconds of CPU per frame, with no GPU and no deep-learning runtime.**

**Author:** Lasith Damindu, Department of Electrical and Electronic Engineering, University of Peradeniya, Sri Lanka
[lasithdamindu2001new@gmail.com](mailto:lasithdamindu2001new@gmail.com) · [LinkedIn](https://www.linkedin.com/in/lasith-damindu-6a0ba7213/) · [Portfolio](https://portfolio-tau-khaki-xzt01utsh6.vercel.app/)

A UR5e with a wrist camera tracks a moving AprilTag (ROS 2 Jazzy, Gazebo, MoveIt Servo). This version replaces the
neural-network gain tuner of the previous design with a **10-parameter policy trained by evolution strategies on CPU**,
plus four cheap mechanisms:

| Component | What it does |
|---|---|
| Target-motion feed-forward | estimates how the target moves the features and cancels it, instead of chasing it with gain |
| Learned gain λ(φ) | 6 interpretable features → λ ∈ [0.05, 5] |
| Event-triggered processing | when the error and target motion are small, skips detection and control for up to 3 frames |
| ROI tag detection | searches only around the previous tag position (OpenCV AprilTag 36h11) |
| Depth fusion | measured depth + closed-form size-based depth, with outlier rejection |

![accuracy vs compute](results/figures/accuracy_vs_compute.png)

## Results (simulation, held-out test set)

540 test episodes per method (9 scenarios × 60, never used for training or tuning). Full tables are in
[results/RESULTS.md](results/RESULTS.md), and method, protocol and limitations are in [REPORT.md](REPORT.md).

| | RA-AVS (balanced) | Fixed gain, tuned (λ = 40) | v1 CAQL (previous design) |
|---|---|---|---|
| Steady-state RMS error [px] | **3.27** [3.08, 3.46] | 3.47 [3.27, 3.68] | 39.46 [37.58, 41.40] |
| Detection + control CPU per frame (real detector in loop) | **345 µs** | 2924 µs (full frame) | 10 701 µs |
| Controller CPU per step | 101.5 µs | 57.2 µs | 7662.7 µs |
| Peak memory | **39 MB** | 38 MB | 685 MB |
| Frames processed | **45.3 %** | 100 % | 100 % |
| Speed-limit saturation / command rate | 58.2 % / 7.11 | 98.5 % / 18.71 | 1.8 % / 2.66 |
| Training | 257.5 CPU-s, no GPU | grid search | 491.3 CPU-s |

What the data show:

- **31× less CPU per frame than the v1 pipeline, and 8.5× less than a full-frame fixed-gain controller.**
- **Accuracy comparable to the best fixed gain overall, with the confidence intervals overlapping.**
  - RA-AVS is **better** on the circle, perturbed-circle, fast-circle and 2-frame-latency scenarios.
  - It is **worse** on the static target, the ship-motion scenario and heavy depth dropout.
  - It converges more slowly on a static target: 1.67 s vs 0.86 s.
- **2.6× smoother commands.** The tuned fixed gain only reaches its accuracy by sitting at the speed limit 98.5% of the time.
- **v1 CAQL tracks poorly**, because its reward penalises gain (REPORT.md §5.4).

These are simulation results. Nothing has been validated in Gazebo or on hardware yet.

## Repository layout

```
ros_ws/src/ra_avs/                 ROS 2 package (also usable as a plain Python package)
  ra_avs/core/                     geometry, controller, depth fusion, ROI detector   (NumPy + OpenCV)
  ra_avs/sim/                      vectorised IBVS simulator, scenarios, metrics      (NumPy)
  ra_avs/learn/es.py               evolution-strategies trainer                       (NumPy)
  ra_avs/baselines/                fixed / adaptive gains; frozen v1 CAQL & Q-learning (PyTorch, optional)
  ra_avs/ros/                      servo node, target mover
  models/ra_avs_{balanced,accuracy}.npz   trained policies (10 numbers each)
  config/params.yaml, launch/main.launch.py, test/
ros_ws/src/ur_simulation_gz, ur_moveit_config, robotiq_description, picknik_accessories   third-party
scripts/       check_sim, train, train_baselines, evaluate, benchmark_*, summarize
results/       episode CSVs, JSON summaries, RESULTS.md, figures
artifacts/     v1 baseline checkpoints used in the evaluation
docker/        Dockerfile (no GPU, no PyTorch unless INSTALL_BASELINES=true)
```

## Quick start

**Without ROS (any OS with Python ≥ 3.10):**

```bash
pip install numpy opencv-contrib-python-headless matplotlib pytest
python3 scripts/check_sim.py                 # simulator self-checks (with failure controls)
cd ros_ws/src/ra_avs && python3 -m pytest -q test/test_core.py test/test_detector.py && cd -
python3 scripts/train.py --tag mine --generations 50   # ~1 CPU-minute
python3 scripts/evaluate.py --part batched && python3 scripts/summarize.py
```

**Gazebo (Docker; on Windows use the `.ps1` scripts):**

```bash
./docker/build.sh            # .\docker\build.ps1
./run.sh                     # .\run.ps1      -> desktop at http://localhost:6080
./exec.sh                    # .\exec.ps1     (second terminal)
./start_sim.sh                               # inside the container: balanced policy, circle
./start_sim.sh policy:=accuracy scenario:=3  # ship-like 6-DoF target motion
./start_sim.sh controller:=fixed             # fixed-gain A/B comparison
```

The node logs `processed %`, `cpu/frame` and the current gain every 10 s.
The tag size (0.04 m, the black border of the tag in `world.sdf`) and the camera intrinsics are read from
`config/params.yaml` and `camera_info`.

**Reproduce the whole study:** `./reproduce.sh` (about 2 h on 2 cores, mostly the v1 CAQL evaluation), or `SKIP_RL=1 ./reproduce.sh`.

## What changed from v1 (RL-Adaptive-Visual-Servoing)

- **Gain tuner:** the neural critic with gradient-ascent action search, background training thread and replay buffer is replaced by a 10-parameter policy trained offline with evolution strategies. PyTorch is no longer a run-time dependency.
- **Interaction matrix when depth is invalid:** the ELM-PSO network is replaced by closed-form size-based depth fusion.
- **New components:** target-motion feed-forward, event-triggered frame skipping, ROI tag detection, and a ship-motion target scenario.
- **Evaluation:** a vectorised simulator matched to the Gazebo tag geometry, held-out evaluation with confidence intervals, and compute benchmarks.

## License and acknowledgements

MIT ([LICENSE](LICENSE)). `ra_avs/baselines/v1` keeps the v1 agents for comparison. They were derived from
MIT-licensed code by N. Saltarelli (Politecnico di Bari, 2025), and that notice is kept in LICENSE. The UR, Robotiq and
PickNik packages keep their own licenses. Code and experiments were produced with AI assistance (see REPORT.md §9).
