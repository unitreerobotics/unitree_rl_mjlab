# Unitree RL Mjlab — H2X SuperMimic Whole-Body Motion Tracking

[中文](README_zh.md)

This branch brings whole-body motion tracking with [SuperMimic](https://github.com/HybridRobotics/supermimic)
(differentiable world model + actor-critic) to the Unitree **H2X (25p9, 31 DoF)**: a single policy tracks all
77 retargeted LAFAN1 motions and runs on the real robot.

The repository contains the full training code, the motion data, trained models and the deployment program.
With an H2X you can:

* **deploy the included policies** directly ([section 4](#4-deployment)), or
* **train your own policy** ([section 2](#2-training)), export it and deploy it the same way.

## 1. Project layout

```
unitree_rl_mjlab/
├── supermimic_H2X/                 # TRAINING (own Python environment)
│   ├── env.sh                      #   source before every command; sets PYTHONPATH and $PY
│   ├── data/                       #   77 LAFAN1 motions retargeted to H2X (.npz, 50 fps)
│   ├── model/                      #   trained model: actor.pt, world_model.pt, run_config.json, eval_77_clips.csv
│   ├── video/                      #   videos: compare/ (sim | real side by side), sim/, real/
│   ├── mjlab_research/             #   mjlab (MuJoCo-Warp simulation and RL environments)
│   │   └── src/mjlab/
│   │       ├── asset_zoo/robots/h2x/       # H2X model h2x.xml, meshes, motor parameters actuators.json
│   │       └── tasks/tracking/config/h2x/  # H2X tracking environment (policy drives 23 joints)
│   └── supermimic/                 #   SuperMimic training framework
│       ├── src/supermimic/
│       │   ├── tasks/h2x_env_cfgs.py   # task SuperMimic-GenCoord-H2X: randomization, rewards
│       │   ├── sim_context.py          # randomization parameters -> world-model sim context
│       │   ├── runners/                # training loop, ONNX export
│       │   └── scripts/                # train / evaluate / play / record_rollout / clip_motion_to_limits
│       └── tests/
├── deploy/robots/h2x/              # DEPLOYMENT (C++, Unitree DDS)
│   ├── main.cpp                    #   entry: DDS init, FSM
│   ├── src/State_SuperMimic.cpp    #   SuperMimic state: observation, ONNX inference, safety checks
│   ├── config/config.yaml          #   FSM, keys, FixStand pose/gains, motion list
│   ├── config/policy/supermimic/   #   deployed policies (policy_motion.onnx) + reference clips (.npz)
│   ├── sim/                        #   H2X 25p9 sim model (h2x.xml, meshes, actuators.json, scene)
│   └── tools/                      #   export_onnx.py (checkpoint -> ONNX), make_sim_scene.py
└── simulate/                       # unitree_mujoco simulator for sim2sim over DDS
```

From training to deployment:

```
supermimic_H2X training ──> checkpoint ──export_onnx.py──> policy_motion.onnx + reference .npz
                                                           ──> deploy/robots/h2x ──> sim2sim ──> real robot
```

## 2. Training

### 2.1 Environment

**Requirements**: Linux, an NVIDIA GPU (24 GB or more, RTX 4090 recommended), [uv](https://docs.astral.sh/uv/).
uv installs Python 3.13. Training uses the environment of `supermimic_H2X/`, independent of the original
unitree_rl_mjlab training environment.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # install uv (skip if installed)

cd supermimic_H2X/supermimic
uv sync --python 3.13       # creates supermimic/.venv and installs ../mjlab_research in editable mode
```

`supermimic/` and `mjlab_research/` must stay side by side. If `uv sync` reports that the lock file is out of
date, run `uv lock` first.

**In every new terminal:**

```bash
cd supermimic_H2X/supermimic
source ../env.sh
```

`env.sh` adds both code trees to `PYTHONPATH` and sets `$PY` to `supermimic/.venv/bin/python`. To use another
existing Python environment, put `export PY=/path/to/python` in `supermimic_H2X/env.local.sh`.

Check the environment:

```bash
$PY -c "import mjlab, supermimic; print('ok')"
$PY -m pytest -q tests
```

**All commands in this section run in `supermimic_H2X/supermimic/` after `source ../env.sh`.**

### 2.2 Train from the data

Train from scratch on all 77 motions (about 0.13 s per iteration on an RTX 4090; 60k iterations ≈ 2.2 h):

```bash
$PY src/supermimic/scripts/train.py SuperMimic-GenCoord-H2X \
  --num-envs 4096 --motion-file "../data/*.npz" \
  --runner.run-name lafan77 \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.optimizer adam --runner.action-noise-std 0.1 \
  --runner.lr-schedule cosine --runner.lr-decay-iterations 50000 --runner.lr-final-ratio 0.03 \
  --runner.reset-bin-duration-s 1.0 \
  --runner.max-iterations 60000 \
  --runner.log-interval 10 --runner.save-interval 1000 --runner.keep-last-checkpoints 10
```

- Output goes to `supermimic/logs/SuperMimic-GenCoord-H2X/<timestamp>_<run-name>/`: checkpoints, training curves
  and `run_config.json`.
- One Ctrl-C finishes the current iteration, saves a checkpoint and exits.
- `--motion-file` takes a single file, a comma-separated list, or a glob.
- Lower `--num-envs` (e.g. 2048) if GPU memory runs out.
- Old checkpoints are deleted during training (`--runner.keep-last-checkpoints`); copy a checkpoint out before
  evaluating or exporting it.

**Continue from the included model** (for example on your own motions):

```bash
M=../model
$PY src/supermimic/scripts/train.py SuperMimic-GenCoord-H2X \
  --num-envs 4096 --motion-file "../data/*.npz" \
  --runner.run-name finetune \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.optimizer adam --runner.action-noise-std 0.1 \
  --runner.lr-schedule cosine --runner.lr-decay-iterations 18000 --runner.lr-final-ratio 0.03 \
  --runner.reset-bin-duration-s 1.0 \
  --runner.init-actor-checkpoint $M --runner.init-wm-checkpoint $M \
  --runner.actor-freeze-iterations 300 --runner.actor-warmup-iterations 500 --runner.actor-lr-scale 0.3 \
  --runner.max-iterations 20000
```

When continuing, lower the actor learning rate (`--runner.actor-lr-scale`) and freeze the actor at first so the
critic can warm up. Unfreezing at the initial learning rate degrades the policy within a few hundred iterations.

| Option | Meaning |
|---|---|
| `--runner.optimizer adam` | required by the learning-rate schedule and actor freezing |
| `--runner.actor-obs proprio` / `history-length 10` | proprioceptive observations with a 10-frame history, as on the robot |
| `--runner.action-noise-std 0.1` | Gaussian noise added to actions during data collection |
| `--runner.reset-bin-duration-s 1.0` | return-weighted reset sampling, 1 s bins along the clip |
| `--runner.init-actor-checkpoint` / `init-wm-checkpoint` | load an existing policy / world model |
| `--runner.actor-freeze-iterations` | freeze the policy at first; train the world model and critic |
| `--runner.actor-warmup-iterations` / `actor-lr-scale` | linear warm-up steps and scale of the policy learning rate after unfreezing |

Training curves:

```bash
uv run --no-sync --with "setuptools<81" tensorboard \
  --logdir logs/SuperMimic-GenCoord-H2X --host 0.0.0.0 --port 6006
```

Watch `Mean reward`, `Train/normalized_step_reward`, `Metrics/motion/error_{body_pos,joint_pos}` and
`Loss/state` (world-model error).

### 2.3 Test a model

**Evaluate** (77 motions take about 10 min on one 4090):

```bash
$PY src/supermimic/scripts/evaluate.py SuperMimic-GenCoord-H2X \
  --checkpoint ../model --motion-file "../data/*.npz" --output ../model/eval.json
```

Prints success rate, normalized return and errors. `--motion-file` can also list a few motions, e.g.
`"../data/walk1_subject1.npz,../data/dance1_subject3.npz"`.

**Replay in the browser:**

```bash
$PY src/supermimic/scripts/play.py SuperMimic-GenCoord-H2X \
  --checkpoint ../model --motion-file ../data/dance1_subject3.npz
```

The terminal prints the address (port 8080 by default, change with `--port`).

**Record a video** (left: the policy in physics simulation; right: the reference):

```bash
MUJOCO_GL=egl $PY src/supermimic/scripts/record_rollout.py SuperMimic-GenCoord-H2X \
  --checkpoint ../model --motion-file ../data/dance1_subject3.npz \
  --duration-s 30 --output ../video/my_rollout.mp4
```

Choose the start with `--start-frame` or `--start-s`; if the robot falls, recording stops at the end of the episode.

`--checkpoint` can also point to your own checkpoint directory
(`supermimic/logs/SuperMimic-GenCoord-H2X/<run>/checkpoints/model_<iter>`).

### 2.4 Your own motion data

The format is mjlab's `.npz`, 50 fps, joint order as in `h2x.xml`:

| Field | Shape | Meaning |
|---|---|---|
| `fps` | (1,) | frame rate |
| `joint_names` | (31,) | joint names |
| `joint_pos` / `joint_vel` | (T, 31) | joint angles (rad) / velocities (rad/s) |
| `root_pos_w` / `root_quat_w` | (T, 3) / (T, 4) | root position (m) / orientation (quaternion wxyz) |
| `root_lin_vel_w` / `root_ang_vel_w` | (T, 3) | root linear / angular velocity |

Before training, clip the joint angles to the soft limits (0.9 × the model limits around the midpoint). A reference
beyond the soft limits is penalized by the `joint_limit` reward and also pushes the reference-following head and
wrist joints into their limits:

```bash
$PY src/supermimic/scripts/clip_motion_to_limits.py SuperMimic-GenCoord-H2X \
  --input ../data/my_motion.npz --output ../data/my_motion_clipped.npz
```

### 2.5 Robot and training setup

- **Control**: the policy drives 23 joints (12 legs, 3 waist, 8 upper and lower arms); the 2 head and 6 wrist
  joints follow the reference.
- **Observation**: proprioception with a 10-frame history, the same interface as on the robot.
- **Sim to real**: joints have dry friction and viscous damping; training randomizes foot friction, torso and
  forearm mass and CoM, joint encoder bias, PD gains, joint friction and damping, and parallel-joint armature.
  These parameters are fed to the world model as sim context. The action-rate penalty is higher than in the
  original G1 recipe to reduce jitter.

## 3. Results

### 3.1 Simulation vs real robot

Left: simulation (MuJoCo); right: real robot. Click a GIF for the full video (about 20–23 s).

| Walk and turn | Walk with raised fists |
|---|---|
| [![Walk and turn](supermimic_H2X/video/compare/1_walk_turn.gif)](supermimic_H2X/video/compare/1_walk_turn.mp4) | [![Walk with raised fists](supermimic_H2X/video/compare/2_push_fist_walk.gif)](supermimic_H2X/video/compare/2_push_fist_walk.mp4) |
| **Push with both arms** | **Dance, hand on head** |
| [![Push with both arms](supermimic_H2X/video/compare/3_push_arms_forward.gif)](supermimic_H2X/video/compare/3_push_arms_forward.mp4) | [![Dance, hand on head](supermimic_H2X/video/compare/4_dance_hand_head.gif)](supermimic_H2X/video/compare/4_dance_hand_head.mp4) |
| **Dance, wave and squat** | **Dance with large twists** |
| [![Dance, wave and squat](supermimic_H2X/video/compare/5_dance_wave_squat.gif)](supermimic_H2X/video/compare/5_dance_wave_squat.mp4) | [![Dance with large twists](supermimic_H2X/video/compare/6_dance_big_twist.gif)](supermimic_H2X/video/compare/6_dance_big_twist.mp4) |

The raw footage is in `supermimic_H2X/video/sim/` (screen recordings) and `supermimic_H2X/video/real/` (camera),
with matching file names. [`model_rollout_dance1_subject3.mp4`](supermimic_H2X/video/model_rollout_dance1_subject3.mp4)
shows the model tracking all of `dance1_subject3` (131 s) in physics simulation; left the policy, right the reference.

### 3.2 Training scale

| Item | Value |
|---|---|
| Hardware | one RTX 4090 |
| Training data | all 77 LAFAN1 motions, about 4.6 h (50 fps, 827k frames) |
| Parallel environments | 4096 |
| Training time | 33,000 iterations, about 70 min |
| Simulated experience | about 135M steps (4096 environments × one step per iteration), about 750 h of robot motion |

### 3.3 Evaluation

Every motion plays from the first to the last frame; all randomization at nominal values, no observation noise,
deterministic actions. A run fails (falls) when root height or orientation leaves the reference by more than a
threshold.

The project covers flat-ground motions only. The `obstacles` category (climbing over obstacles, needs obstacle
terrain, 17 clips) is out of scope and excluded below, leaving 60 motions (about 3.6 h):

| Success (no fall) | Normalized return | Body position error | Body orientation error | Joint angle error |
|---|---|---|---|---|
| 59/60 (98%) | 0.772 | 0.053 m | 0.149 rad | 0.677 rad |

By category:

| Category | Clips | Success | Normalized return | Best two |
|---|---|---|---|---|
| walk | 12 | 12 | 0.848 | walk4_subject1, walk1_subject1 |
| aiming | 5 | 5 | 0.824 | aiming1_subject1, aiming2_subject3 |
| push / pushAndFall / pushAndStumble | 6 | 6 | 0.78–0.90 | push1_subject2, pushAndFall1_subject1 |
| multipleActions | 4 | 4 | 0.764 | multipleActions1_subject4, multipleActions1_subject2 |
| fight / fightAndSports | 5 | 5 | 0.75–0.76 | fight1_subject5, fightAndSports1_subject4 |
| jumps | 3 | 3 | 0.757 | jumps1_subject1, jumps1_subject5 |
| sprint / run | 6 | 6 | 0.72–0.74 | sprint1_subject2, run1_subject2 |
| ground / fallAndGetUp | 11 | 11 | 0.72–0.73 | ground1_subject1, fallAndGetUp3_subject1 |
| dance | 8 | 7 | 0.724 | dance1_subject3, dance2_subject3 |

Per-clip results: `supermimic_H2X/model/eval_77_clips.csv`.

**Limitations**: flat-ground motions only (the `obstacles` category needs obstacle terrain); generalization to
motions outside the training set has not been tested.

## 4. Deployment

The controller runs on a PC connected to the robot by Ethernet (or to the bundled MuJoCo simulator) and talks
Unitree DDS. Everything it needs is in `deploy/robots/h2x/`: the trained policies (ONNX), the reference motions
and the H2X 25p9 robot model for simulation.

```
Passive ──L2+Up──> FixStand ──(motion key)──> SuperMimic motion ──(motion finished)──> FixStand
   ^                                                                                       │
   └───────────────────────────────── L2+B (from any state) ──────────────────────────────┘
```

* **FixStand** — holds the H2X up by joint position control alone (no policy): a balanced stance with the
  knees ~19° bent and stiff leg gains. In simulation it stands indefinitely and rejects 80 N torso pushes.
* **SuperMimic motions** — ten motions, each started from FixStand by a key combination. When a motion
  finishes, the controller switches back to FixStand.

### 4.1 Motions and keys

All motion keys work **in FixStand only**. Hold the shoulder button first, then press the second key.

| Key | Motion | Length | Policy / reference |
|---|---|---|---|
| **R2 + A** | Walking (LAFAN1 walk1_subject2, 7.8–34.8 s) | 27 s | `walk1_subject2` |
| **R1 + Up** | Walk and turn | 20 s | `lafan_multi` / walk4_subject1 |
| **R1 + Right** | Walk with raised fists | 20 s | `lafan_multi` / push1_subject2 |
| **R1 + Down** | Push with both arms | 20 s | `lafan_multi` / push1_subject2 |
| **R1 + Left** | Half-crouch aiming | 20 s | `lafan_multi` / aiming1_subject1 |
| **R1 + A** | Step, turn and aim | 20 s | `lafan_multi` / aiming1_subject1 |
| **R1 + X** | Dance, hand on head | 20 s | `lafan_multi` / dance1_subject3 |
| **R1 + Y** | Dance, wave and squat | 20 s | `lafan_multi` / dance1_subject3 |
| **L1 + A** | Big leg-extension lunges | 20 s | `lafan_multi` / multipleActions1_subject4 |
| **L1 + X** | Dance with large twists | 20 s | `lafan_multi` / dance1_subject3 |
| **L2 + Up** | Passive → FixStand | | |
| **L2 + B** | Any state → Passive (damping) | | |

Included policies: `lafan_multi` is `supermimic_H2X/model` exported to ONNX; `walk1_subject2` is a single-clip
policy for the R2 + A walk.

> **Safety.** Every motion starts from a pose close to FixStand. Only the R2 + A walking clip is chosen to
> also *end* still and upright; the other nine end wherever the 20 s segment ends, and FixStand (which
> has no balance control) may not be able to catch the robot then. On the real robot keep it on a gantry
> or safety rope, and be ready to press **L2 + B**.

### 4.2 Requirements and build

* Ubuntu 20.04 / 22.04 PC, x86_64
* [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git) and
  [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)
* `sudo apt install libyaml-cpp-dev libboost-program-options-dev libeigen3-dev zlib1g-dev libfmt-dev libspdlog-dev`
* onnxruntime is bundled in `deploy/thirdparty`.

```bash
cd deploy/robots/h2x
mkdir -p build && cd build
cmake .. && make -j
```

CMake finds unitree_sdk2 in the default prefix or `/opt/unitree_robotics`.

### 4.3 Simulation (sim2sim) — do this first

Build the simulator:
```bash
cd simulate && mkdir -p build && cd build && cmake .. && make -j8
```
Edit `simulate/config.yaml`:
```yaml
robot: "h2x"
robot_scene: "deploy/robots/h2x/sim/scene_h2x_sim.xml"
enable_elastic_band: 1      # the robot starts hanging on a virtual band
use_joystick: 1             # gamepad on /dev/input/js0 (required)
```
Run from the repository root (two terminals):
```bash
./simulate/build/unitree_mujoco
cd deploy/robots/h2x/build && ./h2x_ctrl --network=lo
```
1. **L2 + Up** → FixStand: the robot straightens up within 3 s.
2. Press **9** in the simulator window to release the band (7 / 8 shorten / lengthen it). The robot stands.
3. Press a motion key from 4.1. After the motion the controller returns to FixStand.
4. **L2 + B** → Passive at any time.

Alternative to the band: `enable_elastic_band: 0`, `start_paused: 2` — physics starts only when the
controller commands joint stiffness (FixStand), so the robot starts standing.

### 4.4 Real robot

1. **Power on suspended.** Hang the robot on the gantry, power it on and wait for `zero-torque` mode.
2. **Debug mode.** Press **L2 + R2** on the remote. The robot enters `debug mode` (joints damped) and the
   onboard motion control releases the low-level command channel.
3. **Network.** Connect the PC to the robot by Ethernet and set the PC to `192.168.123.222 / 255.255.255.0`.
   Find the interface name with `ip addr` (e.g. `enp5s0`).
4. **Start.**
   ```bash
   cd deploy/robots/h2x/build
   ./h2x_ctrl --network=enp5s0
   ```
   It waits for `rt/lowstate`, then starts in Passive. It refuses to start while another process publishes
   `rt/lowcmd` — in that case the robot is not in debug mode.
5. **Stand.** Press **L2 + Up** while the robot still hangs. When it holds the stance, lower it until both
   feet carry the weight; keep the rope slack but attached.
6. **Motions.** Press a motion key (4.1). Stop at any time with **L2 + B**.

The remote is read from `rt/lowstate` (the Unitree remote paired with the robot). Do not enable
`virtual_remote_keys` on the robot.

### 4.5 Safety behaviour

| Condition | Action |
|---|---|
| L2 + B | Passive (damping) from any state |
| No `rt/lowstate` for 1 s | Passive |
| During a motion: pelvis orientation > 60° away from the heading-aligned reference for 5 frames (after 0.5 s) | Passive |
| During a motion: pelvis tilt beyond `tilt_grav_z` | Passive |
| Motion finished | FixStand |

Every motion run is logged to `deploy/robots/h2x/log/supermimic/supermimic_<time>.csv` (reference / command /
measured joint angles and joint torques per frame).

### 4.6 Deploy your own policy

1. **Export to ONNX.** Multi-clip training saves only `actor.pt` per checkpoint (small datasets get
   `policy_motion.onnx` automatically). In `supermimic_H2X/supermimic`, after `source ../env.sh`:
   ```bash
   $PY ../../deploy/robots/h2x/tools/export_onnx.py \
       --checkpoint logs/SuperMimic-GenCoord-H2X/<run>/checkpoints/model_<iter> \
       --clip ../data/<any_clip>.npz \
       --output ../../deploy/robots/h2x/config/policy/supermimic/my_policy/exported/policy_motion.onnx
   ```
   `--clip` can be any training clip; it only goes into graph outputs the controller does not use. With
   onnxruntime installed, the script compares the ONNX graph with the torch policy. (Exporting
   `--checkpoint ../model` reproduces the included `lafan_multi` policy exactly.)
2. **Copy the reference clips** you want to play from `supermimic_H2X/data/` (or your own, clipped with
   `clip_motion_to_limits.py`) to `deploy/robots/h2x/config/policy/supermimic/my_policy/params/`.
3. **Add a state** per motion to `deploy/robots/h2x/config/config.yaml`:
   ```yaml
   FSM:
     _:
       MyMotion: {id: 13, type: SuperMimic}
     FixStand:
       transitions:
         MyMotion: LB + Y.on_pressed
     MyMotion:
       transitions: {Passive: LT + B.on_pressed}
       policy: config/policy/supermimic/my_policy/exported/policy_motion.onnx
       motion_file: config/policy/supermimic/my_policy/params/<clip>.npz
       start_frame: 1234        # 50 Hz frames
       play_frames: 1000
   ```
   Settings shared by all motions live in `SuperMimic_common`. The npz needs `joint_pos`, `joint_vel`,
   `root_quat_w` (wxyz), `joint_names` (31, same order as the ONNX metadata) and `fps` = 50. Choose a start
   frame close to the FixStand pose, quasi-static, in double support; for a safe hand-back also end that way.
   States sharing a policy or npz load it once.
4. **Sim2sim first (4.3), then the real robot (4.4).**

### 4.7 Policy interface

`policy_motion.onnx` — inputs `obs[1,1590]`, `time_step[1,1]`; output `actions[1,23]` (the other outputs
are not used). The ONNX metadata carries the joint names, kp/kd, default pose and action scales; the
controller reads them from there and checks them against the reference npz at start-up.

* `obs[0:910]` — 10-frame history, term-major (each term's 10 frames, oldest first): projected gravity (3),
  gyro (3), q − default (31), dq (31), last action (23). The first frame fills all 10 slots.
* `obs[910:1530]` — 10 future reference frames t, t+5, …, t+45 (clamped to the clip): q (31), dq (31).
* `obs[1530:1590]` — for the same frames, rot6d of R_pelvis⁻¹ · R_yaw · R_ref; R_yaw aligns the reference
  heading with the robot heading at motion start; rot6d = first two columns, row-major.
* 23 policy joints (legs, waist, shoulders, elbows): target = default + action × scale. Wrists and head
  follow the reference; the arms are driven from the reference directly with stiffer gains
  (`direct_reference_joints`, `gain_override`).

Joint arrays follow the ONNX metadata order (head after waist); the controller maps them by name to the SDK
motor order (legs 0–11, waist 12–14, left arm 15–21, right arm 22–28, head 29–30).

`deploy/robots/h2x/tools/make_sim_scene.py` rebuilds `sim/scene_h2x_sim.xml` from `sim/h2x.xml` and
`sim/actuators.json` (training armature, joint friction/damping and contact parameters; 31 motors in SDK order;
1 ms step — the simulator applies PD in its own 1 kHz thread).

## 5. Other robots

Velocity tracking and motion imitation training and deployment for the other robots (GO2, A2, AS2, G1, R1,
H1_2, H2) in `src/`, `scripts/` and `deploy/robots/` are unchanged from unitree_rl_mjlab; see the
[README on the main branch](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/README.md).

## 🎉 Acknowledgements and citation

`supermimic_H2X/` is modified and extended from:

| Directory | Source | License | Changes in this repository |
|---|---|---|---|
| `supermimic_H2X/supermimic/` | [SuperMimic](https://github.com/HybridRobotics/supermimic) (HybridRobotics), based on commit `5fb9229` | Apache-2.0 | H2X task, extended sim context, policy freeze / warm-up, local logging, evaluation and recording scripts |
| `supermimic_H2X/mjlab_research/` | [mjlab](https://github.com/mujocolab/mjlab) (mujocolab), HybridRobotics `mjlab_research` branch, based on commit `379c55e` | Apache-2.0 | H2X robot and tracking environment; configurable reset-sampling bins; unrelated robots, tasks and docs removed |

Both directories keep their original `LICENSE`. Modified source files state the modification at the top; new
source files state the project they are based on.

Also used or referenced:

- [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (BSD-3-Clause, Copyright (c) 2016-2022 HangZhou
  YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")): `h2x.xml` is converted from the URDF in
  `robots/h2x_description` (parallel-mechanism motor bodies merged into their parents); meshes from the same directory.
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (Apache-2.0): physics simulation.
- [BeyondMimic / whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking): reward and termination design of the tracking task.
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl.git): reinforcement learning algorithms.
- Acknowledged by SuperMimic: [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE),
  [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model), [DreamerV3](https://github.com/danijar/dreamerv3).
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge, CC BY-NC-ND 4.0): original motion capture of the motion data.

If you use this repository, please cite SuperMimic and mjlab:

- SuperMimic: [project page](https://supermimic.github.io) · [paper](https://arxiv.org/abs/2610.28480)
- mjlab:

```bibtex
@article{zakka2026mjlab,
  title   = {mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning},
  author  = {Zakka, Kevin and Liao, Qiayuan and Yi, Brent and Le Lay, Louis and
             Sreenath, Koushil and Abbeel, Pieter},
  journal = {arXiv preprint arXiv:2601.22074},
  year    = {2026}
}
```

When using the LAFAN1 motions, follow its license and cite: Harvey et al., *Robust Motion In-betweening*,
ACM TOG (SIGGRAPH) 2020.

## 📄 License

This project is released under the [Apache License 2.0](LICENSE). Third-party components and motion data keep
their original licenses, see [doc/license](doc/license), `supermimic_H2X/supermimic/LICENSE` and
`supermimic_H2X/mjlab_research/LICENSE`.
