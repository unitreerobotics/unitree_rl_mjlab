# Unitree RL Mjlab —— H2X SuperMimic 全身动作跟踪

[English](README.md)

本分支在宇树 **H2X（25p9，31 自由度）** 上实现基于 [SuperMimic](https://github.com/HybridRobotics/supermimic)
（可微世界模型 + actor-critic）的全身动作跟踪：一个策略跟踪 LAFAN1 全部 77 条重定向动作，并部署到实物。

仓库包含完整的训练代码、动作数据、训练好的模型和部署程序。有 H2X 机器人即可：

* **直接部署**仓库自带的策略（见[第 4 节](#4-部署)）；
* 或者**训练自己的策略**（[第 2 节](#2-训练)），导出后按同样方式部署。

## 1. 项目结构

```
unitree_rl_mjlab/
├── supermimic_H2X/                 # 训练（独立的 Python 环境）
│   ├── env.sh                      #   每次运行前 source，设置 PYTHONPATH 和 $PY
│   ├── data/                       #   77 条重定向到 H2X 的 LAFAN1 动作（.npz，50 fps）
│   ├── model/                      #   训练好的模型：actor.pt、world_model.pt、run_config.json、eval_77_clips.csv
│   ├── video/                      #   效果视频：compare/（仿真|实物拼接）、sim/、real/
│   ├── mjlab_research/             #   mjlab（MuJoCo-Warp 仿真与 RL 环境）
│   │   └── src/mjlab/
│   │       ├── asset_zoo/robots/h2x/       # H2X 模型 h2x.xml、网格、电机参数 actuators.json
│   │       └── tasks/tracking/config/h2x/  # H2X 跟踪环境（策略控制 23 个关节）
│   └── supermimic/                 #   SuperMimic 训练框架
│       ├── src/supermimic/
│       │   ├── tasks/h2x_env_cfgs.py   # 任务 SuperMimic-GenCoord-H2X：随机化、奖励
│       │   ├── sim_context.py          # 随机化参数 → 世界模型的模拟上下文
│       │   ├── runners/                # 训练循环、ONNX 导出
│       │   └── scripts/                # train / evaluate / play / record_rollout / clip_motion_to_limits
│       └── tests/
├── deploy/robots/h2x/              # 部署（C++，宇树 DDS）
│   ├── main.cpp                    #   入口：DDS 初始化、状态机
│   ├── src/State_SuperMimic.cpp    #   SuperMimic 状态：观测、ONNX 推理、安全检查
│   ├── config/config.yaml          #   状态机、按键、FixStand 姿态与增益、动作列表
│   ├── config/policy/supermimic/   #   部署用策略（policy_motion.onnx）与参考动作（.npz）
│   ├── sim/                        #   仿真用 H2X 25p9 模型（h2x.xml、meshes、actuators.json、场景）
│   └── tools/                      #   export_onnx.py（checkpoint → ONNX）、make_sim_scene.py
└── simulate/                       # unitree_mujoco 仿真器，通过 DDS 做 sim2sim
```

训练到部署的流程：

```
supermimic_H2X 训练 ──> checkpoint ──export_onnx.py──> policy_motion.onnx + 参考 .npz
                                                        ──> deploy/robots/h2x ──> sim2sim ──> 真机
```

## 2. 训练

### 2.1 环境配置

**依赖**：Linux、NVIDIA GPU（显存 24 GB 及以上，推荐 RTX 4090）、[uv](https://docs.astral.sh/uv/)。Python 3.13 由 uv 自动安装。
训练使用 `supermimic_H2X/` 自己的环境，与仓库原有的 mjlab 训练环境无关。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # 安装 uv（已安装可跳过）

cd supermimic_H2X/supermimic
uv sync --python 3.13       # 创建 supermimic/.venv，并以可编辑方式安装 ../mjlab_research
```

`supermimic/` 与 `mjlab_research/` 必须保持同级目录。如果 `uv sync` 提示锁文件与依赖不一致，先执行 `uv lock`。

**每次打开新终端：**

```bash
cd supermimic_H2X/supermimic
source ../env.sh
```

`env.sh` 会把两份代码加入 `PYTHONPATH`，并把 `$PY` 设为 `supermimic/.venv/bin/python`。
如需使用其他已装好的 Python 环境，在 `supermimic_H2X/env.local.sh` 中写 `export PY=/path/to/python`。

检查环境：

```bash
$PY -c "import mjlab, supermimic; print('ok')"
$PY -m pytest -q tests
```

**本节以下命令都在 `supermimic_H2X/supermimic/` 目录下、执行 `source ../env.sh` 之后运行。**

### 2.2 有数据：直接训练

在全部 77 条动作上从零训练（RTX 4090 上约 0.13 s/迭代，6 万次迭代约 2.2 小时）：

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

- 结果写入 `supermimic/logs/SuperMimic-GenCoord-H2X/<时间戳>_<run-name>/`，包括 checkpoint、训练曲线和 `run_config.json`。
- 按一次 Ctrl-C 会跑完当前迭代、保存 checkpoint 后退出。
- `--motion-file` 可以是单个文件、逗号分隔的多个文件，或通配符。
- 显存不足时可减小 `--num-envs`（如 2048）。
- 训练过程中旧的 checkpoint 会被自动删除（`--runner.keep-last-checkpoints`）；要评估或导出的 checkpoint 请先复制出来。

**在本仓库模型上继续训练**（例如换成自己的动作）：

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

继续训练时要降低 actor 学习率（`--runner.actor-lr-scale`），并先冻结 actor 一段时间让 critic 预热。
直接用初始学习率解冻，策略会在几百次迭代内退化。

| 参数 | 说明 |
|---|---|
| `--runner.optimizer adam` | 学习率调度和 actor 冻结都需要 Adam |
| `--runner.actor-obs proprio` / `history-length 10` | 策略只用本体观测，带 10 帧历史，与实物部署一致 |
| `--runner.action-noise-std 0.1` | 采集数据时给动作加的高斯噪声 |
| `--runner.reset-bin-duration-s 1.0` | 按回报加权的重置采样，时间轴按 1 s 分箱 |
| `--runner.init-actor-checkpoint` / `init-wm-checkpoint` | 加载已有的策略 / 世界模型 |
| `--runner.actor-freeze-iterations` | 开头冻结策略，先训练世界模型和 critic |
| `--runner.actor-warmup-iterations` / `actor-lr-scale` | 解冻后策略学习率的线性升温步数和倍率 |

训练曲线：

```bash
uv run --no-sync --with "setuptools<81" tensorboard \
  --logdir logs/SuperMimic-GenCoord-H2X --host 0.0.0.0 --port 6006
```

主要关注 `Mean reward`、`Train/normalized_step_reward`、`Metrics/motion/error_{body_pos,joint_pos}` 和 `Loss/state`（世界模型误差）。

### 2.3 有模型：直接测试

**评估**（77 条动作在一张 4090 上约 10 分钟）：

```bash
$PY src/supermimic/scripts/evaluate.py SuperMimic-GenCoord-H2X \
  --checkpoint ../model --motion-file "../data/*.npz" --output ../model/eval.json
```

输出成功率、归一化回报和各项误差。`--motion-file` 也可以只给几条动作，例如 `"../data/walk1_subject1.npz,../data/dance1_subject3.npz"`。

**网页回放：**

```bash
$PY src/supermimic/scripts/play.py SuperMimic-GenCoord-H2X \
  --checkpoint ../model --motion-file ../data/dance1_subject3.npz
```

终端会打印访问地址（默认端口 8080，可用 `--port` 修改），在浏览器中打开即可。

**录制视频**（左为物理仿真中的策略，右为参考动作）：

```bash
MUJOCO_GL=egl $PY src/supermimic/scripts/record_rollout.py SuperMimic-GenCoord-H2X \
  --checkpoint ../model --motion-file ../data/dance1_subject3.npz \
  --duration-s 30 --output ../video/my_rollout.mp4
```

用 `--start-frame` 或 `--start-s` 选择起点；中途摔倒时录制在 episode 结束处停止。

`--checkpoint` 也可以指向自己训练得到的 checkpoint 目录（`supermimic/logs/SuperMimic-GenCoord-H2X/<run>/checkpoints/model_<迭代数>`）。

### 2.4 使用自己的动作数据

数据格式为 mjlab 的 `.npz`，50 fps，关节顺序与 `h2x.xml` 相同：

| 字段 | 形状 | 说明 |
|---|---|---|
| `fps` | (1,) | 帧率 |
| `joint_names` | (31,) | 关节名 |
| `joint_pos` / `joint_vel` | (T, 31) | 关节角（rad）/ 角速度（rad/s） |
| `root_pos_w` / `root_quat_w` | (T, 3) / (T, 4) | 根位置（m）/ 姿态（四元数 wxyz） |
| `root_lin_vel_w` / `root_ang_vel_w` | (T, 3) | 根线速度 / 角速度 |

训练前先把关节角裁到软限位以内（模型限位的 0.9 倍，以中点为基准）。超出软限位的参考动作会被 `joint_limit` 奖励惩罚，
也会把跟随参考的头部、手腕关节顶到限位上：

```bash
$PY src/supermimic/scripts/clip_motion_to_limits.py SuperMimic-GenCoord-H2X \
  --input ../data/my_motion.npz --output ../data/my_motion_clipped.npz
```

### 2.5 机器人与训练设置

- **控制**：策略控制 23 个关节（腿 12、腰 3、大臂和小臂 8），头部 2 个、手腕 6 个关节直接跟随参考动作。
- **观测**：本体感觉加 10 帧历史，与实物部署接口一致。
- **仿真到实物**：关节加入干摩擦和粘滞阻尼；训练中随机化脚底摩擦、躯干和小臂的质量与质心、关节编码器偏差、PD 增益、关节摩擦与阻尼、并联关节惯量。
  这些随机化参数会作为模拟上下文输入世界模型。动作变化率惩罚高于原始 G1 配方，以减少抖动。

## 3. 效果

### 3.1 仿真 vs 实物

左侧为仿真（MuJoCo），右侧为实物。点击动图可查看完整视频（约 20–23 s）。

| 行走转身 | 推拳行走 |
|---|---|
| [![行走转身](supermimic_H2X/video/compare/1_walk_turn.gif)](supermimic_H2X/video/compare/1_walk_turn.mp4) | [![推拳行走](supermimic_H2X/video/compare/2_push_fist_walk.gif)](supermimic_H2X/video/compare/2_push_fist_walk.mp4) |
| **双臂前推** | **抱头舞蹈** |
| [![双臂前推](supermimic_H2X/video/compare/3_push_arms_forward.gif)](supermimic_H2X/video/compare/3_push_arms_forward.mp4) | [![抱头舞蹈](supermimic_H2X/video/compare/4_dance_hand_head.gif)](supermimic_H2X/video/compare/4_dance_hand_head.mp4) |
| **挥手下蹲** | **大幅扭转** |
| [![挥手下蹲](supermimic_H2X/video/compare/5_dance_wave_squat.gif)](supermimic_H2X/video/compare/5_dance_wave_squat.mp4) | [![大幅扭转](supermimic_H2X/video/compare/6_dance_big_twist.gif)](supermimic_H2X/video/compare/6_dance_big_twist.mp4) |

原始素材在 `supermimic_H2X/video/sim/`（仿真录屏）和 `supermimic_H2X/video/real/`（实物拍摄），同名文件一一对应。
[`model_rollout_dance1_subject3.mp4`](supermimic_H2X/video/model_rollout_dance1_subject3.mp4) 是本模型在物理仿真中完整跟踪
`dance1_subject3`（131 s）的回放，左为策略、右为参考动作。

### 3.2 训练规模

| 项目 | 数值 |
|---|---|
| 硬件 | 单张 RTX 4090 |
| 训练数据 | LAFAN1 全部 77 条动作，约 4.6 小时（50 fps，82.7 万帧） |
| 并行环境 | 4096 |
| 训练时长 | 33,000 次迭代，约 70 分钟 |
| 采集的仿真数据 | 约 1.35 亿步（每次迭代 4096 个环境各走一步），相当于约 750 小时的机器人动作 |

### 3.3 评估结果

每条动作从第 1 帧完整播放到最后一帧；所有随机化取名义值，观测不加噪声，策略输出确定性动作。
根节点高度或姿态偏离参考超过阈值即判为失败（摔倒）。

本项目只考虑平地动作，`obstacles` 类（翻越障碍物，需要障碍地形，共 17 条）不在考虑范围内，以下统计不包含这一类，共 60 条动作（约 3.6 小时）：

| 成功率（未摔倒） | 归一化回报 | 刚体位置误差 | 刚体姿态误差 | 关节角误差 |
|---|---|---|---|---|
| 59/60（98%） | 0.772 | 0.053 m | 0.149 rad | 0.677 rad |

按动作类别：

| 类别 | 条数 | 成功 | 归一化回报 | 表现最好的两条 |
|---|---|---|---|---|
| walk | 12 | 12 | 0.848 | walk4_subject1、walk1_subject1 |
| aiming | 5 | 5 | 0.824 | aiming1_subject1、aiming2_subject3 |
| push / pushAndFall / pushAndStumble | 6 | 6 | 0.78–0.90 | push1_subject2、pushAndFall1_subject1 |
| multipleActions | 4 | 4 | 0.764 | multipleActions1_subject4、multipleActions1_subject2 |
| fight / fightAndSports | 5 | 5 | 0.75–0.76 | fight1_subject5、fightAndSports1_subject4 |
| jumps | 3 | 3 | 0.757 | jumps1_subject1、jumps1_subject5 |
| sprint / run | 6 | 6 | 0.72–0.74 | sprint1_subject2、run1_subject2 |
| ground / fallAndGetUp | 11 | 11 | 0.72–0.73 | ground1_subject1、fallAndGetUp3_subject1 |
| dance | 8 | 7 | 0.724 | dance1_subject3、dance2_subject3 |

逐条结果见 `supermimic_H2X/model/eval_77_clips.csv`。

**已知限制**：只考虑平地动作，需要障碍地形的 `obstacles` 类不在考虑范围内；没有在训练集以外的动作上验证泛化能力。

## 4. 部署

控制程序运行在通过网线连接机器人的 PC 上（或连接仓库自带的 MuJoCo 仿真器），经宇树 DDS 通信。
部署所需的内容全部在 `deploy/robots/h2x/` 中：训练好的策略（ONNX）、参考动作，以及仿真用的 H2X 25p9 机器人模型。

```
Passive ──L2+上──> FixStand ──(动作按键)──> SuperMimic 动作 ──(播放结束)──> FixStand
   ^                                                                          │
   └──────────────────────────── L2+B（任意状态） ────────────────────────────┘
```

* **FixStand（固定站立）**：只靠关节位置控制把 H2X 站住，不依赖策略。姿态为膝盖约弯 19° 的平衡站姿，腿部增益较硬。
  仿真中可以一直站立，躯干受 80 N 推力也不倒。
* **SuperMimic 动作**：共 10 个，都在 FixStand 下用组合键触发；动作播完后控制器自动切回 FixStand。

### 4.1 动作与按键

所有动作按键**只在 FixStand 下有效**。先按住肩键，再按第二个键。

| 按键 | 动作 | 时长 | 策略 / 参考 |
|---|---|---|---|
| **R2 + A** | 行走（LAFAN1 walk1_subject2，7.8–34.8 s） | 27 s | `walk1_subject2` |
| **R1 + 上** | 走路转身 | 20 s | `lafan_multi` / walk4_subject1 |
| **R1 + 右** | 举拳行走 | 20 s | `lafan_multi` / push1_subject2 |
| **R1 + 下** | 双手前推 | 20 s | `lafan_multi` / push1_subject2 |
| **R1 + 左** | 半蹲瞄准 | 20 s | `lafan_multi` / aiming1_subject1 |
| **R1 + A** | 跨步转身瞄准 | 20 s | `lafan_multi` / aiming1_subject1 |
| **R1 + X** | 舞蹈（手扶头） | 20 s | `lafan_multi` / dance1_subject3 |
| **R1 + Y** | 舞蹈（挥手深蹲） | 20 s | `lafan_multi` / dance1_subject3 |
| **L1 + A** | 大幅伸腿弓步 | 20 s | `lafan_multi` / multipleActions1_subject4 |
| **L1 + X** | 舞蹈大幅扭转 | 20 s | `lafan_multi` / dance1_subject3 |
| **L2 + 上** | Passive → FixStand | | |
| **L2 + B** | 任意状态 → Passive（阻尼） | | |

自带策略：`lafan_multi` 就是 `supermimic_H2X/model` 导出的 ONNX；`walk1_subject2` 是 R2 + A 行走用的单片段策略。

> **安全提示**：所有动作都从接近 FixStand 的姿态开始。只有 R2 + A 的行走片段专门选了**结束时也静止直立**；
> 另外 9 个动作在 20 s 处直接结束，此时 FixStand（没有平衡控制）不一定接得住机器人。真机上请保持吊架或保护绳，
> 随时准备按 **L2 + B**。

### 4.2 环境依赖与编译

* Ubuntu 20.04 / 22.04，x86_64 PC
* [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git) 与 [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)
* `sudo apt install libyaml-cpp-dev libboost-program-options-dev libeigen3-dev zlib1g-dev libfmt-dev libspdlog-dev`
* onnxruntime 已放在 `deploy/thirdparty` 中。

```bash
cd deploy/robots/h2x
mkdir -p build && cd build
cmake .. && make -j
```

CMake 会在默认路径或 `/opt/unitree_robotics` 下查找 unitree_sdk2。

### 4.3 仿真验证（sim2sim）—— 上真机前先做

编译仿真器：
```bash
cd simulate && mkdir -p build && cd build && cmake .. && make -j8
```
修改 `simulate/config.yaml`：
```yaml
robot: "h2x"
robot_scene: "deploy/robots/h2x/sim/scene_h2x_sim.xml"
enable_elastic_band: 1      # 开局时机器人挂在虚拟弹力绳上
use_joystick: 1             # 需要连接手柄 /dev/input/js0
```
在仓库根目录运行（两个终端）：
```bash
./simulate/build/unitree_mujoco
cd deploy/robots/h2x/build && ./h2x_ctrl --network=lo
```
1. **L2 + 上** → FixStand：机器人在 3 s 内站直。
2. 在仿真窗口按 **9** 松开弹力绳（7 / 8 缩短 / 放长），机器人自己站住。
3. 按 4.1 表中的动作键，播完后自动回到 FixStand。
4. 任何时候按 **L2 + B** 进入 Passive。

不用弹力绳的方式：`enable_elastic_band: 0`、`start_paused: 2`，仿真器会等控制器下发关节刚度（进入 FixStand）后才开始物理，机器人以站姿开局。

### 4.4 真机部署

1. **吊装上电**：机器人挂在吊架上开机，等待进入`零力矩模式`。
2. **调试模式**：遥控器按 **L2 + R2**，机器人进入`调试模式`（关节阻尼），机载运动控制让出底层指令通道。
3. **网络**：用网线连接 PC 与机器人，PC 网卡设置为 `192.168.123.222 / 255.255.255.0`，用 `ip addr` 查看网卡名（如 `enp5s0`）。
4. **启动**：
   ```bash
   cd deploy/robots/h2x/build
   ./h2x_ctrl --network=enp5s0
   ```
   程序等待 `rt/lowstate` 后以 Passive 启动。如果有其他进程在发布 `rt/lowcmd`，程序会拒绝启动，这说明机器人没有进入调试模式。
5. **站立**：机器人仍吊着时按 **L2 + 上**，站姿稳定后慢慢放低，让双脚承重；保护绳放松但不要摘掉。
6. **动作**：按 4.1 节的动作键，随时可按 **L2 + B** 停止。

手柄信号从 `rt/lowstate` 读取（即与机器人配对的宇树遥控器）。真机上不要打开 `virtual_remote_keys`。

### 4.5 安全机制

| 条件 | 动作 |
|---|---|
| L2 + B | 任意状态 → Passive（阻尼） |
| `rt/lowstate` 超过 1 s 未更新 | Passive |
| 动作中：骨盆朝向与（对齐航向后的）参考偏差 > 60°，连续 5 帧（开头 0.5 s 不判） | Passive |
| 动作中：骨盆倾斜超过 `tilt_grav_z` | Passive |
| 动作播放结束 | FixStand |

每次动作都会记录到 `deploy/robots/h2x/log/supermimic/supermimic_<时间>.csv`（每帧的参考 / 指令 / 实测关节角与关节力矩）。

### 4.6 部署自己训练的策略

1. **导出 ONNX**：多动作训练的 checkpoint 只保存 `actor.pt`（数据量小的训练会自动在 checkpoint 中导出 `policy_motion.onnx`）。
   在 `supermimic_H2X/supermimic` 下 `source ../env.sh` 后运行：
   ```bash
   $PY ../../deploy/robots/h2x/tools/export_onnx.py \
       --checkpoint logs/SuperMimic-GenCoord-H2X/<run>/checkpoints/model_<迭代数> \
       --clip ../data/<任一片段>.npz \
       --output ../../deploy/robots/h2x/config/policy/supermimic/my_policy/exported/policy_motion.onnx
   ```
   `--clip` 任选一条训练片段即可，它只写进控制器不使用的输出。装有 onnxruntime 时，脚本会对比 ONNX 与 torch 策略的输出。
   （用 `--checkpoint ../model` 导出的结果与自带的 `lafan_multi` 策略完全一致。）
2. **复制参考动作**：把要播放的片段从 `supermimic_H2X/data/`（或自己的动作，先用 `clip_motion_to_limits.py` 裁到限位内）复制到
   `deploy/robots/h2x/config/policy/supermimic/my_policy/params/`。
3. **加状态**：在 `deploy/robots/h2x/config/config.yaml` 中为每个动作加一个状态：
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
       motion_file: config/policy/supermimic/my_policy/params/<片段>.npz
       start_frame: 1234        # 50 Hz 帧号
       play_frames: 1000
   ```
   所有动作共用的参数写在 `SuperMimic_common` 中。npz 需要包含 `joint_pos`、`joint_vel`、`root_quat_w`（wxyz）、
   `joint_names`（31 个，顺序与 ONNX 元数据一致）和 `fps` = 50。起始帧应接近 FixStand 姿态、准静止、双脚着地；
   希望播完能安全交还 FixStand 的话，结束帧也按同样标准选。共用同一个策略或 npz 的多个状态只加载一次。
4. **先 sim2sim（4.3），再真机（4.4）。**

### 4.7 策略接口

`policy_motion.onnx`：输入 `obs[1,1590]`、`time_step[1,1]`，输出 `actions[1,23]`（其余输出不使用）。ONNX 元数据中
带有关节名、kp/kd、默认姿态和动作缩放，控制器启动时从中读取，并与参考 npz 交叉核对。

* `obs[0:910]`：10 帧历史，按项排列（每项的 10 帧连续存放，从旧到新）：重力投影（3）、陀螺仪（3）、q − 默认角（31）、
  dq（31）、上一步动作（23）。第一帧填满全部 10 个位置。
* `obs[910:1530]`：未来 10 帧参考（t, t+5, …, t+45，超出片段取末帧）：q（31）、dq（31）。
* `obs[1530:1590]`：同样 10 帧的 R_pelvis⁻¹ · R_yaw · R_ref 的 rot6d；R_yaw 在动作开始时把参考航向对齐到机器人当前航向；
  rot6d 取旋转矩阵前两列、按行展开。
* 23 个策略关节（腿、腰、肩、肘）：目标角 = 默认角 + 动作 × 缩放。手腕和头跟随参考；手臂直接跟随参考并使用更硬的增益
  （`direct_reference_joints`、`gain_override`）。

关节数组顺序与 ONNX 元数据一致（头在腰之后），控制器按关节名映射到 SDK 电机顺序（腿 0–11、腰 12–14、左臂 15–21、右臂 22–28、头 29–30）。

`deploy/robots/h2x/tools/make_sim_scene.py` 根据 `sim/h2x.xml` 和 `sim/actuators.json` 重新生成 `sim/scene_h2x_sim.xml`（armature、
关节摩擦/阻尼、接触参数与训练一致；31 个电机按 SDK 顺序；1 ms 步长，因为仿真器在独立的 1 kHz 线程里计算 PD）。

## 5. 其他机器人

仓库中 `src/`、`scripts/` 和 `deploy/robots/` 下其他机器人（GO2、A2、AS2、G1、R1、H1_2、H2）的速度跟踪与动作模仿训练、部署
保持 unitree_rl_mjlab 原样，说明见 [main 分支的 README](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/README_zh.md)。

## 🎉 致谢与引用

`supermimic_H2X/` 由以下开源项目修改、扩展而来：

| 目录 / 内容 | 来源 | 许可 | 本仓库的改动 |
|---|---|---|---|
| `supermimic_H2X/supermimic/` | [SuperMimic](https://github.com/HybridRobotics/supermimic)（HybridRobotics），基于提交 `5fb9229` | Apache-2.0 | 新增 H2X 任务、模拟上下文扩展、策略冻结/升温、本地日志、评估与录制脚本等 |
| `supermimic_H2X/mjlab_research/` | [mjlab](https://github.com/mujocolab/mjlab)（mujocolab），取自 HybridRobotics 的 `mjlab_research` 分支，基于提交 `379c55e` | Apache-2.0 | 新增 H2X 机器人与跟踪环境；重置采样分箱可配置；删除与本项目无关的机器人、任务和文档 |

两个目录分别保留原有的 `LICENSE`。被修改的源文件在开头注明了修改说明，新增的源文件在开头注明了所基于的项目。

另外还用到或参考了：

- [unitree_ros](https://github.com/unitreerobotics/unitree_ros)（BSD-3-Clause，Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY
  CO.,LTD. ("Unitree Robotics")）：`h2x.xml` 由其中 `robots/h2x_description` 的 URDF 转换而来（并联机构电机刚体并入父刚体），
  网格取自同一目录。
- [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)（Apache-2.0）：物理仿真。
- [BeyondMimic / whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)：动作跟踪任务的奖励与终止设计。
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl.git)：强化学习算法实现。
- SuperMimic 致谢的 [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE)、
  [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model)、[DreamerV3](https://github.com/danijar/dreamerv3)。
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)（Ubisoft La Forge，CC BY-NC-ND 4.0）：动作数据的原始动捕来源。

使用本仓库时，请引用 SuperMimic 与 mjlab：

- SuperMimic：[项目主页](https://supermimic.github.io) · [论文](https://arxiv.org/abs/2610.28480)
- mjlab：

```bibtex
@article{zakka2026mjlab,
  title   = {mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning},
  author  = {Zakka, Kevin and Liao, Qiayuan and Yi, Brent and Le Lay, Louis and
             Sreenath, Koushil and Abbeel, Pieter},
  journal = {arXiv preprint arXiv:2601.22074},
  year    = {2026}
}
```

使用 LAFAN1 动作时，请遵守其许可并引用：Harvey et al., *Robust Motion In-betweening*, ACM TOG (SIGGRAPH) 2020。

## 📄 许可证

本项目基于 [Apache License 2.0](LICENSE) 发布。第三方组件与动作数据沿用其原有许可证，详见 [doc/license](doc/license)
以及 `supermimic_H2X/supermimic/LICENSE`、`supermimic_H2X/mjlab_research/LICENSE`。
