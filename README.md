# Unitree RL Mjlab


## ✳️ Overview
Unitree RL Mjlab is a reinforcement learning project built upon the
[mjlab](https://github.com/mujocolab/mjlab.git), using MuJoCo as its 
physics simulation backend, currently supporting Unitree GO2, A2, AS2, G1, R1, H1_2, H2 and H2X.

**This branch** adds SuperMimic whole-body motion tracking for the H2X: training code in
[`supermimic_H2X/`](supermimic_H2X/README.md) and deployment in [`deploy/robots/h2x/`](deploy/robots/h2x/README.md),
with data and trained models included — see [H2X SuperMimic: Training and Deployment](#5-h2x-supermimic-training-and-deployment).

Mjlab combines [Isaac Lab](https://github.com/isaac-sim/IsaacLab)'s proven API
with best-in-class [MuJoCo](https://github.com/google-deepmind/mujoco_warp)
physics to provide lightweight, modular abstractions for RL robotics research
and sim-to-real deployment.

<div align="center">

| <div align="center">  MuJoCo </div>                                                                                                                                           | <div align="center"> Physical </div>                                                                                                                                               |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/g1-velocity.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> | <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/g1-velocity-real.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> |

</div>


## 📦 Installation and Configuration

Please refer to [setup.md](doc/setup_en.md) for installation and configuration steps.

This version targets **mjlab v1.6.0**, MuJoCo / MuJoCo-Warp 3.11, and RSL-RL 5.4.2.
Upgrade an existing environment with `python -m pip install --upgrade -e .` from the repository root.
Python 3.10–3.13 is supported; Python 3.11 is recommended.


## 🔁 Process Overview

The basic workflow for using reinforcement learning to achieve motion control is:

`Train` → `Play` → `Sim2Real`

- **Train**: The agent interacts with the MuJoCo simulation and optimizes policies through reward maximization.
- **Play**: Replay trained policies to verify expected behavior.
- **Sim2Real**: Deploy trained policies to physical Unitree robots for real-world execution.


## 🛠️ Usage Guide

### 1. Velocity Tracking Training

Run the following command to train a velocity tracking policy:

```bash
python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096
```

Multi-GPU Training: Scale to multiple GPUs using --gpu-ids:

```bash
python scripts/train.py Unitree-G1-Flat \
  --gpu-ids '[0, 1]' \
  --env.scene.num-envs=4096
```

- The first argument (e.g., `Unitree-G1-Flat`) specifies the training task. Common flat velocity tracking tasks:
  - Unitree-GO2-Flat
  - Unitree-G1-Flat
  - Unitree-G1-23DOF-Flat
  - Unitree-H1_2-Flat
  - Unitree-A2-Flat
  - Unitree-R1-Flat

  Run `python scripts/list_envs.py` to list all registered training environments (including rough terrain, AS2, H2, H2X, and all tracking tasks).

- Training logs are recorded with TensorBoard by default (`logs/rsl_rl/...`). View curves with `tensorboard --logdir logs/rsl_rl`.

> [!NOTE]
> For more details, refer to the mjlab documentation:
> [mjlab documentation](https://mujocolab.github.io/mjlab/index.html).

> The v1.6 CLI uses Python collection syntax: lists such as `'[0, 1]'` and tuples such as
> `'(512, 256, 128)'`. Scalar arguments keep their existing syntax.

### 2. Motion Imitation Training

Train a Unitree G1 to mimic reference motion sequences.

<div style="margin-left: 20px;">

#### 2.1 Prepare Motion Files

Prepare csv motion files in `src/assets/motions/g1/` and convert them to npz format:

```bash
python scripts/csv_to_npz.py \
--input-file src/assets/motions/g1/dance1_subject2.csv \
--output-name dance1_subject2.npz \
--input-fps 30 \
--output-fps 50 \
--robot g1 # g1 or g1_23dof
```

**npz files will be stored at:** `src/assets/motions/g1/...`

#### 2.2 Training

After generating the NPZ file, launch imitation training:

```bash
python scripts/train.py Unitree-G1-Tracking-No-State-Estimation --motion_file=src/assets/motions/g1/dance1_subject2.npz --env.scene.num-envs=4096
```

Available tasks:
  - Unitree-G1-Tracking-No-State-Estimation
  - Unitree-G1-23DOF-Tracking-No-State-Estimation

</div>

> [!NOTE]
> For detailed motion imitation instructions, refer to the BeyondMimic documentation:
> [BeyondMimic documentation](https://github.com/HybridRobotics/whole_body_tracking/blob/main/README.md#motion-preprocessing--registry-setup).

#### ⚙️  Parameter Description
- `--env.scene`: simulation scene configuration (e.g., num_envs, dt, ground type, gravity, disturbances)
- `--env.observations`: observation space configuration (e.g., joint state, IMU, commands, etc.)
- `--env.rewards`: reward terms used for policy optimization
- `--env.commands`: task commands (e.g., velocity, pose, or motion targets)
- `--env.terminations`: termination conditions for each episode
- `--agent.seed`: random seed for reproducibility
- `--agent.resume`: resume from the last saved checkpoint when enabled
- `--agent.logger`: logging backend (`tensorboard` by default)
- `--agent.algorithm`: reinforcement learning algorithm configuration (PPO, hyperparameters, etc.)

**Training results are stored at**：`logs/rsl_rl/<robot>_(velocity | tracking)/<date_time>/model_<iteration>.pt`

### 3. Simulation Validation

To visualize policy behavior in MuJoCo:

Velocity tracking:
```bash
python scripts/play.py Unitree-G1-Flat --checkpoint_file=logs/rsl_rl/g1_velocity/2026-xx-xx_xx-xx-xx/model_xx.pt
```

Motion imitation:
```bash
python scripts/play.py Unitree-G1-Tracking-No-State-Estimation --motion_file=src/assets/motions/g1/dance1_subject2.npz --checkpoint_file=logs/rsl_rl/g1_tracking/2026-xx-xx_xx-xx-xx/model_xx.pt
```

**Note**：

- During training, `policy.onnx` is also exported for deployment onto physical robots.

**Visualization**：

| GO2                              | G1                             | H1_2                               | G1_mimic                          |
|----------------------------------|--------------------------------|------------------------------------|-----------------------------------|
| ![go2](doc/gif/go2-velocity.gif) | ![g1](doc/gif/g1-velocity.gif) | ![h1_2](doc/gif/h1_2-velocity.gif) | ![g1_mimic](doc/gif/g1-mimic.gif) |

### 4. Real Deployment

Before deployment, install the required communication tools:
- [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git)
- [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)

<div style="margin-left: 20px;">

#### 4.1 Power On the Robot
Start the robot in suspended state and wait until it enters `zero-torque` mode.

#### 4.2 Enable Debug Mode
While in `zero-torque` mode, press `L2 + R2` on the controller. The robot will enter `debug mode` with joint damping enabled.

#### 4.3 Connect to the Robot
Connect your PC to the robot via Ethernet. Configure the network as:
- Address：`192.168.123.222`
- Netmask：`255.255.255.0`

Use `ifconfig` to determine the Ethernet device name for deployment.

#### 4.4 Compilation

Example: Unitree G1 velocity control.
Place `policy.onnx` into: `deploy/robots/g1/config/policy/velocity/v0/exported`.
Then compile:

```bash
cd deploy/robots/g1
mkdir build && cd build
cmake .. && make
```

#### 4.5 Deployment

## 4.5.1 Simulation Deployment

Before deploying on the real robot, it is recommended to perform simulation deployment using [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
to prevent abnormal behaviors on the physical robot. This framework has already integrated it.

Build unitree_mujoco：

```bash
cd simulate
mkdir build && cd build
cmake .. && make -j8
```

Launch the simulator (note that a gamepad must be connected):

```bash
./simulate/build/unitree_mujoco
```

You can select the corresponding robot in `simulate/config.yaml`

Launch the simulation control program:

```bash
cd deploy/robots/g1/build
./g1_ctrl --network=lo
```

## 4.5.2 Real-Robot Deployment

Launch the control program on the real robot:

```bash
cd deploy/robots/g1/build
./g1_ctrl --network=enp5s0
```

**Arguments**：
- `network`: The network interface used to connect to the robot. Use `lo` for simulation deployment, and `enp5s0` for the real robot(You can check it using the `ifconfig` command) 

</div>

**Deployment Results**：

| GO2                                                    | G1                                                    | H1_2           | G1_mimic                                           |
|--------------------------------------------------------|-------------------------------------------------------|----------------|----------------------------------------------------|
| <img src="doc/gif/go2-velocity-real.gif" width="300"/> | <img src="doc/gif/g1-velocity-real.gif" width="300"/> | <img src="doc/gif/h1_2-velocity-real.gif" width="300"/> | <img src="doc/gif/g1-mimic-real.gif" width="300"/> |


### 5. H2X SuperMimic: Training and Deployment

This branch adds whole-body motion tracking with [SuperMimic](https://github.com/HybridRobotics/supermimic)
for the **H2X (25p9)**: the training code, the motion data, trained models, and a ready-to-run deployment.
With a robot you can (A) deploy the included policies directly, or (B) train your own policy and deploy it the
same way.

#### 5.1 Project layout

```
unitree_rl_mjlab/
├── supermimic_H2X/                 # TRAINING (self-contained, own README and Python env)
│   ├── README.md                   #   training guide (Chinese): setup, train, evaluate, replay, own motions
│   ├── env.sh                      #   source before every command; sets PYTHONPATH and $PY
│   ├── data/                       #   77 LAFAN1 motions retargeted to H2X (.npz, 50 fps)
│   ├── model/                      #   trained multi-motion model (actor.pt, world_model.pt, run_config.json)
│   ├── mjlab_research/             #   mjlab fork used by SuperMimic (H2X model, tracking env)
│   ├── supermimic/                 #   SuperMimic training framework (train / evaluate / play / record)
│   └── video/                      #   sim vs real videos
├── deploy/robots/h2x/              # DEPLOYMENT (C++, Unitree DDS)
│   ├── README.md                   #   deployment guide: keys, sim2sim, real robot, safety, policy interface
│   ├── config/config.yaml          #   FSM: Passive / FixStand / 10 SuperMimic motions, remote keys
│   ├── config/policy/supermimic/   #   deployed policies (policy_motion.onnx) + reference clips (.npz)
│   ├── src/State_SuperMimic.cpp    #   SuperMimic state: observation, ONNX inference, safety checks
│   ├── sim/                        #   H2X 25p9 robot model and scene for the simulator
│   └── tools/export_onnx.py        #   checkpoint -> policy_motion.onnx (bridge from training to deployment)
└── simulate/                       # unitree_mujoco simulator for sim2sim over DDS
```

The rest of this repository (`src/`, `scripts/`) is the original unitree_rl_mjlab training for the other
robots; SuperMimic does not use it. `supermimic_H2X/` uses its own Python environment (uv, Python 3.13), set up
as described in [supermimic_H2X/README.md](supermimic_H2X/README.md).

#### 5.2 (A) Deploy the included policies

```bash
cd deploy/robots/h2x && mkdir -p build && cd build && cmake .. && make -j
./h2x_ctrl --network=lo        # simulation (simulate/ with deploy/robots/h2x/sim/scene_h2x_sim.xml)
./h2x_ctrl --network=enp5s0    # real robot, in debug mode (L2 + R2)
```

`Passive --L2+Up--> FixStand --motion key--> SuperMimic motion --finished--> FixStand`; `L2 + B` → Passive
from any state. Motion keys: `R2 + A`, `R1 + Up/Right/Down/Left/A/X/Y`, `L1 + A/X`.
Full guide (simulation, real-robot steps, safety, policy interface, adding motions):
[deploy/robots/h2x/README.md](deploy/robots/h2x/README.md).

Included policies: `lafan_multi` is `supermimic_H2X/model` exported to ONNX (nine motions);
`walk1_subject2` is a single-clip policy for the `R2 + A` walk.

#### 5.3 (B) Train your own policy and deploy it

1. **Set up and train** in `supermimic_H2X/` — see [supermimic_H2X/README.md](supermimic_H2X/README.md)
   (train from scratch on `data/`, fine-tune `model/`, or add your own motions). Checkpoints are written to
   `supermimic_H2X/supermimic/logs/SuperMimic-GenCoord-H2X/<run>/checkpoints/model_<iter>/`.
2. **Export** the checkpoint to the deploy format (run inside `supermimic_H2X/supermimic` after
   `source ../env.sh`):
   ```bash
   $PY ../../deploy/robots/h2x/tools/export_onnx.py \
       --checkpoint logs/SuperMimic-GenCoord-H2X/<run>/checkpoints/model_<iter> \
       --clip ../data/<any_clip>.npz \
       --output ../../deploy/robots/h2x/config/policy/supermimic/my_policy/exported/policy_motion.onnx
   ```
   (Runs on small datasets already contain `policy_motion.onnx` in each checkpoint.)
3. **Copy the reference clips** you want to play to `deploy/robots/h2x/config/policy/supermimic/my_policy/params/`.
4. **Add a state** per motion in `deploy/robots/h2x/config/config.yaml` (policy, clip, start frame, length,
   key) — [section 9 of the deployment guide](deploy/robots/h2x/README.md#9-adding-or-changing-a-motion).
5. **Verify in sim2sim**, then run on the real robot (sections 5–6 of the deployment guide).

## 🎉  Acknowledgements

This project would not be possible without the contributions of the following repositories:

- [mjlab](https://github.com/mujocolab/mjlab.git): training and execution framework
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking.git): versatile humanoid motion tracking framework
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl.git): reinforcement learning algorithm implementation
- [mujoco_warp](https://github.com/google-deepmind/mujoco_warp.git): GPU-accelerated rendering and simulation interface
- [mujoco](https://github.com/google-deepmind/mujoco.git): high-fidelity rigid-body physics engine

## 📄  License

This project is released under the [Apache License 2.0](LICENSE). Third-party
components and motion data keep their original licenses, see [doc/license](doc/license).
