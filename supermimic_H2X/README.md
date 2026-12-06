# SuperMimic × H2X：人形机器人全身动作跟踪

本项目在 [SuperMimic](https://github.com/HybridRobotics/supermimic)（可微世界模型 + actor-critic 的全身动作跟踪框架）上接入宇树 H2X（31 自由度），
用一个策略跟踪 LAFAN1 全部 77 条重定向动作，并部署到实物。

仓库附带全部动作数据（`data/`）和训练好的模型（`model/`）：配置好环境即可直接训练，也可以直接用模型评估、回放和录制视频。

## 效果：仿真 vs 实物

左侧为仿真（MuJoCo），右侧为实物。点击动图可查看完整视频（约 20–23 s）。

| 行走转身 | 推拳行走 |
|---|---|
| [![行走转身](video/compare/1_walk_turn.gif)](video/compare/1_walk_turn.mp4) | [![推拳行走](video/compare/2_push_fist_walk.gif)](video/compare/2_push_fist_walk.mp4) |
| **双臂前推** | **抱头舞蹈** |
| [![双臂前推](video/compare/3_push_arms_forward.gif)](video/compare/3_push_arms_forward.mp4) | [![抱头舞蹈](video/compare/4_dance_hand_head.gif)](video/compare/4_dance_hand_head.mp4) |
| **挥手下蹲** | **大幅扭转** |
| [![挥手下蹲](video/compare/5_dance_wave_squat.gif)](video/compare/5_dance_wave_squat.mp4) | [![大幅扭转](video/compare/6_dance_big_twist.gif)](video/compare/6_dance_big_twist.mp4) |

原始素材在 `video/sim/`（仿真录屏）和 `video/real/`（实物拍摄），同名文件一一对应。
`video/model_rollout_dance1_subject3.mp4` 是本模型在物理仿真中完整跟踪 `dance1_subject3`（131 s）的回放，左为策略、右为参考动作。

## 训练规模

| 项目 | 数值 |
|---|---|
| 硬件 | 单张 RTX 4090 |
| 训练数据 | LAFAN1 全部 77 条动作，约 4.6 小时（50 fps，82.7 万帧） |
| 并行环境 | 4096 |
| 训练时长 | 33,000 次迭代，约 70 分钟 |
| 采集的仿真数据 | 约 1.35 亿步（每次迭代 4096 个环境各走一步），相当于约 750 小时的机器人动作 |

## 评估结果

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

逐条结果见 `model/eval_77_clips.csv`。

---

## 目录结构

```
supermimic_H2X/
├── README.md
├── env.sh                    # 设置 PYTHONPATH 与 $PY，所有命令前先 source
├── data/                     # 动作数据：77 条 LAFAN1 动作（.npz）
├── model/                    # 训练好的模型
├── video/                    # 效果视频
│   ├── compare/              #   仿真 | 实物 拼接视频及预览动图
│   ├── sim/                  #   仿真录屏
│   └── real/                 #   实物拍摄
├── mjlab_research/           # mjlab（MuJoCo-Warp 仿真与 RL 环境）
│   └── src/mjlab/
│       ├── asset_zoo/robots/h2x/       # H2X 模型 h2x.xml、网格、电机参数 actuators.json
│       └── tasks/tracking/config/h2x/  # H2X 跟踪环境（策略控制 23 个关节）
└── supermimic/               # 训练框架
    ├── src/supermimic/
    │   ├── tasks/h2x_env_cfgs.py   # 任务 SuperMimic-GenCoord-H2X：随机化、奖励
    │   ├── sim_context.py          # 随机化参数 → 世界模型的模拟上下文
    │   ├── runners/                # 训练循环
    │   └── scripts/                # train / evaluate / play / record_rollout / clip_motion_to_limits
    └── tests/
```

数据和模型目录的内容：

```
data/
├── aiming1_subject1.npz
├── ...                       # 共 77 个
└── walk4_subject1.npz
model/
├── actor.pt                  # 策略
├── world_model.pt            # 世界模型（含模拟上下文的归一化参数）
├── run_config.json           # 训练配置（评估、回放、微调都会读取）
└── eval_77_clips.csv         # 77 条动作的逐条评估结果
```

---

## 环境配置

**依赖**：Linux、NVIDIA GPU（显存 24 GB 及以上，推荐 RTX 4090）、[uv](https://docs.astral.sh/uv/)。Python 3.13 由 uv 自动安装。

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

---

## 使用说明

以下命令都在 `supermimic/` 目录下、执行 `source ../env.sh` 之后运行。

### 有数据：直接训练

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

### 有模型：直接测试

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

### 使用自己的动作数据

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

---

## 机器人与训练设置

- **控制**：策略控制 23 个关节（腿 12、腰 3、大臂和小臂 8），头部 2 个、手腕 6 个关节直接跟随参考动作。
- **观测**：本体感觉加 10 帧历史，与实物部署接口一致。
- **仿真到实物**：关节加入干摩擦和粘滞阻尼；训练中随机化脚底摩擦、躯干和小臂的质量与质心、关节编码器偏差、PD 增益、关节摩擦与阻尼、并联关节惯量。
  这些随机化参数会作为模拟上下文输入世界模型。动作变化率惩罚高于原始 G1 配方，以减少抖动。

## 已知限制

- 只考虑平地动作，需要障碍地形的 `obstacles` 类不在考虑范围内。
- 没有在训练集以外的动作上验证泛化能力。

## 致谢与引用

本仓库由以下开源项目修改、扩展而来：

| 目录 / 内容 | 来源 | 许可 | 本仓库的改动 |
|---|---|---|---|
| `supermimic/` | [SuperMimic](https://github.com/HybridRobotics/supermimic)（HybridRobotics），基于提交 `5fb9229` | Apache-2.0 | 新增 H2X 任务、模拟上下文扩展、策略冻结/升温、本地日志、评估与录制脚本等 |
| `mjlab_research/` | [mjlab](https://github.com/mujocolab/mjlab)（mujocolab），取自 HybridRobotics 的 `mjlab_research` 分支，基于提交 `379c55e` | Apache-2.0 | 新增 H2X 机器人与跟踪环境；重置采样分箱可配置；删除与本项目无关的机器人、任务和文档 |

两个目录分别保留原有的 `LICENSE`。被修改的源文件在开头注明了修改说明，新增的源文件在开头注明了所基于的项目。

另外还用到或参考了：

- [unitree_ros](https://github.com/unitreerobotics/unitree_ros)（BSD-3-Clause，Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY
  CO.,LTD. ("Unitree Robotics")）：`h2x.xml` 由其中 `robots/h2x_description` 的 URDF 转换而来（并联机构电机刚体并入父刚体），
  `meshes/` 中的网格取自同一目录。
- [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)（Apache-2.0）：物理仿真。
- [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking)：动作跟踪任务的奖励与终止设计。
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
