# H2X（25p9）—— 固定站立 + SuperMimic 部署

[English](README.md)

本目录用于在 **宇树 H2X（25p9）** 上部署 SuperMimic 全身动作跟踪策略。控制程序运行在通过网线连接机器人的
PC 上（或连接仓库自带的 MuJoCo 仿真器），经宇树 DDS 通信，状态机框架与本仓库其他机器人相同。部署所需的
内容全部包含在内：训练好的策略（ONNX）、参考动作，以及仿真用的 H2X 25p9 机器人模型。训练这些策略的代码在仓库根目录的
[`supermimic_H2X/`](../../../supermimic_H2X/README.md)。

```
Passive ──L2+上──> FixStand ──(动作按键)──> SuperMimic 动作 ──(播放结束)──> FixStand
   ^                                                                          │
   └──────────────────────────── L2+B（任意状态） ────────────────────────────┘
```

* **FixStand（固定站立）**：只靠关节位置控制把 H2X 站住，不依赖策略。姿态为膝盖约弯 19° 的平衡站姿，腿部增益较硬。
  仿真中可以一直站立，躯干受 80 N 推力也不倒。
* **SuperMimic 动作**：共 10 个，都在 FixStand 下用组合键触发；动作播完后控制器自动切回 FixStand。

## 1. 动作与按键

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

> **安全提示**：所有动作都从接近 FixStand 的姿态开始。只有 R2 + A 的行走片段专门选了**结束时也静止直立**；
> 另外 9 个动作在 20 s 处直接结束，此时 FixStand（没有平衡控制）不一定接得住机器人。真机上请保持吊架或保护绳，
> 随时准备按 **L2 + B**。

## 2. 目录内容

| 路径 | 内容 |
|---|---|
| `main.cpp` | 入口：DDS 初始化、状态机 |
| `src/State_SuperMimic.cpp`、`include/State_SuperMimic.h` | SuperMimic 状态（每个动作一个实例） |
| `config/config.yaml` | 状态机、按键、FixStand 姿态与增益、动作列表 |
| `config/policy/supermimic/walk1_subject2/` | 策略 `exported/policy_motion.onnx` + 参考 `params/walk1_subject2.npz` |
| `config/policy/supermimic/lafan_multi/` | 多动作策略（由 `supermimic_H2X/model` 导出）+ 5 段参考动作（`params/*.npz`） |
| `sim/h2x.xml`、`sim/meshes/`、`sim/actuators.json` | H2X 25p9 机器人模型与电机参数 |
| `sim/scene_h2x_sim.xml` | 仿真场景（由 `tools/make_sim_scene.py` 生成） |
| `tools/export_onnx.py` | 把 SuperMimic 训练的 checkpoint 导出为 `policy_motion.onnx` |

## 3. 环境依赖

* Ubuntu 20.04 / 22.04，x86_64 PC
* [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git) 与 [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)
* `sudo apt install libyaml-cpp-dev libboost-program-options-dev libeigen3-dev zlib1g-dev libfmt-dev libspdlog-dev`
* onnxruntime 已放在 `deploy/thirdparty` 中。

## 4. 编译

```bash
cd deploy/robots/h2x
mkdir -p build && cd build
cmake .. && make -j
```

CMake 会在默认路径或 `/opt/unitree_robotics` 下查找 unitree_sdk2。

## 5. 仿真验证（sim2sim）—— 上真机前先做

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
运行（两个终端）：
```bash
./simulate/build/unitree_mujoco
cd deploy/robots/h2x/build && ./h2x_ctrl --network=lo
```
1. **L2 + 上** → FixStand：机器人在 3 s 内站直。
2. 在仿真窗口按 **9** 松开弹力绳（7 / 8 缩短 / 放长），机器人自己站住。
3. 按上表中的动作键，播完后自动回到 FixStand。
4. 任何时候按 **L2 + B** 进入 Passive。

不用弹力绳的方式：`enable_elastic_band: 0`、`start_paused: 2`，仿真器会等控制器下发关节刚度（进入 FixStand）后才开始物理，机器人以站姿开局。

## 6. 真机部署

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
6. **动作**：按第 1 节的动作键，随时可按 **L2 + B** 停止。

手柄信号从 `rt/lowstate` 读取（即与机器人配对的宇树遥控器）。真机上不要打开 `virtual_remote_keys`。

## 7. 安全机制

| 条件 | 动作 |
|---|---|
| L2 + B | 任意状态 → Passive（阻尼） |
| `rt/lowstate` 超过 1 s 未更新 | Passive |
| 动作中：骨盆朝向与（对齐航向后的）参考偏差 > 60°，连续 5 帧（开头 0.5 s 不判） | Passive |
| 动作中：骨盆倾斜超过 `tilt_grav_z` | Passive |
| 动作播放结束 | FixStand |

每次动作都会记录到 `log/supermimic/supermimic_<时间>.csv`（每帧的参考 / 指令 / 实测关节角与关节力矩）。

## 8. 策略接口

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

## 9. 增加或修改动作

在 `config/config.yaml` 中加一个状态：
```yaml
FSM:
  _:
    MyMotion: {id: 13, type: SuperMimic}
  FixStand:
    transitions:
      MyMotion: LB + Y.on_pressed
  MyMotion:
    transitions: {Passive: LT + B.on_pressed}
    policy: config/policy/supermimic/<名称>/exported/policy_motion.onnx
    motion_file: config/policy/supermimic/<名称>/params/<片段>.npz
    start_frame: 1234        # 50 Hz 帧号
    play_frames: 1000
```
所有动作共用的参数写在 `SuperMimic_common` 中。npz 需要包含 `joint_pos`、`joint_vel`、`root_quat_w`（wxyz）、
`joint_names`（31 个，顺序与 ONNX 元数据一致）和 `fps` = 50。起始帧应接近 FixStand 姿态、准静止、双脚着地；
希望播完能安全交还 FixStand 的话，结束帧也按同样标准选。共用同一个策略或 npz 的多个状态只加载一次。

**使用自己训练的策略**：用 [`supermimic_H2X/`](../../../supermimic_H2X/README.md) 训练后导出 checkpoint（在
`supermimic_H2X/supermimic` 下 `source ../env.sh` 后运行；`--clip` 任选一条训练片段即可，它只写进控制器不使用的输出）：
```bash
$PY ../../deploy/robots/h2x/tools/export_onnx.py --checkpoint <checkpoint目录> --clip ../data/<片段>.npz \
    --output ../../deploy/robots/h2x/config/policy/supermimic/<名称>/exported/policy_motion.onnx
```
把要播放的片段从 `supermimic_H2X/data/`（或自己的动作，先用 `clip_motion_to_limits.py` 裁到限位内）复制到
`config/policy/supermimic/<名称>/params/`，按上面的方式加状态，先在 sim2sim 中验证。

`tools/make_sim_scene.py` 根据 `sim/h2x.xml` 和 `sim/actuators.json` 重新生成 `sim/scene_h2x_sim.xml`（armature、
关节摩擦/阻尼、接触参数与训练一致；31 个电机按 SDK 顺序；1 ms 步长，因为仿真器在独立的 1 kHz 线程里计算 PD）。
