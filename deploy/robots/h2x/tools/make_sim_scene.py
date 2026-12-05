#!/usr/bin/env python3
"""Build the sim2sim MuJoCo scene for H2X 25p9 from the *training* asset.

Physics comes from the same files the SuperMimic policy was trained on:
  sim/h2x.xml           bodies, inertias, joint limits, effort limits (H2X 25p9 training asset)
  sim/actuators.json    armature + the joint losses h2x_constants.py derives from it
                        (frictionloss = 3% Y1, damping = min(0.3 Y1 / X1, 3))
  collision settings    contype 0 / conaffinity 1 / condim 3 / friction 0.8 / solref (0.01, 1)

What is added for the Unitree SDK2 bridge (simulate/):
  - 31 torque motors in SDK motor order (head pitch/yaw last), ctrlrange = effort limit
  - jointpos / jointvel / jointactuatorfrc sensors in the same order (the bridge
    reads sensordata[0:nu], [nu:2nu], [2nu:3nu])
  - imu_quat / imu_gyro / imu_acc / frame_pos / frame_vel on the pelvis IMU site
  - floor, light, 0.001 s step: the bridge computes PD in its own 1 kHz thread, so the physics
    step must match it (0.002 s made light joints such as head yaw oscillate)

usage: python3 deploy/robots/h2x/tools/make_sim_scene.py  (writes deploy/robots/h2x/sim/scene_h2x_sim.xml)
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "sim"

SDK_ORDER = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "head_pitch_joint", "head_yaw_joint",
]
FRICTION_TORQUE_RATIO = 0.03
VISCOUS_TORQUE_RATIO = 0.3
VISCOUS_DAMPING_MAX = 3.0


def main():
    tree = ET.parse(ASSETS / "h2x.xml")
    root = tree.getroot()
    groups = json.loads((ASSETS / "actuators.json").read_text())["groups"]

    joints = {j.get("name"): j for j in root.iter("joint") if j.get("type") != "free"}
    missing = [n for n in SDK_ORDER if n not in joints]
    assert not missing, missing
    assert len(joints) == len(SDK_ORDER), sorted(set(joints) - set(SDK_ORDER))

    # joint losses + armature, exactly as h2x_constants.H2X_ACTUATORS
    effort = {}
    for name in SDK_ORDER:
        hit = [p for p in groups.values() if any(re.fullmatch(e, name) for e in p["joint_names_expr"])]
        assert len(hit) == 1, (name, len(hit))
        p = hit[0]
        j = joints[name]
        j.set("armature", f"{p['armature']:.8g}")
        j.set("frictionloss", f"{FRICTION_TORQUE_RATIO * p['Y1']:.6g}")
        j.set("damping", f"{min(VISCOUS_TORQUE_RATIO * p['Y1'] / p['X1'], VISCOUS_DAMPING_MAX):.6g}")
        effort[name] = p["effort_limit_sim"]

    # collisions: robot vs ground only, training contact parameters
    for g in root.iter("geom"):
        if (g.get("name") or "").endswith("_collision"):
            g.set("contype", "0")
            g.set("conaffinity", "1")
            g.set("condim", "3")
            g.set("priority", "1")
            g.set("friction", "0.8")
            g.set("solref", "0.01 1")

    root.insert(1, ET.fromstring('<option timestep="0.001" integrator="implicitfast"/>'))
    vis = ET.fromstring(
        '<visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>'
        '<global azimuth="-140" elevation="-20"/></visual>')
    root.insert(2, vis)
    asset = root.find("asset")
    asset.append(ET.fromstring('<texture type="2d" name="groundplane" builtin="checker" mark="edge" '
                               'rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>'))
    asset.append(ET.fromstring('<material name="groundplane" texture="groundplane" texuniform="true" '
                               'texrepeat="5 5" reflectance="0.2"/>'))
    world = root.find("worldbody")
    world.insert(0, ET.fromstring('<light pos="0 0 3.5" dir="0 0 -1" directional="true"/>'))
    world.insert(1, ET.fromstring('<geom name="floor" size="0 0 0.05" type="plane" material="groundplane" '
                                  'contype="1" conaffinity="0" friction="0.8" solref="0.01 1"/>'))
    pelvis = world.find("body[@name='pelvis']")
    pelvis.set("pos", "0 0 1.0")

    act = ET.SubElement(root, "actuator")
    for n in SDK_ORDER:
        e = effort[n]
        ET.SubElement(act, "motor", name=n.replace("_joint", ""), joint=n, ctrlrange=f"{-e:g} {e:g}")

    old = root.find("sensor")
    root.remove(old)
    sen = ET.SubElement(root, "sensor")
    for n in SDK_ORDER:
        ET.SubElement(sen, "jointpos", name=n.replace("_joint", "_pos"), joint=n)
    for n in SDK_ORDER:
        ET.SubElement(sen, "jointvel", name=n.replace("_joint", "_vel"), joint=n)
    for n in SDK_ORDER:
        ET.SubElement(sen, "jointactuatorfrc", name=n.replace("_joint", "_torque"), joint=n)
    ET.SubElement(sen, "framequat", name="imu_quat", objtype="site", objname="imu")
    ET.SubElement(sen, "gyro", name="imu_gyro", site="imu")
    ET.SubElement(sen, "accelerometer", name="imu_acc", site="imu")
    ET.SubElement(sen, "framepos", name="frame_pos", objtype="site", objname="imu")
    ET.SubElement(sen, "framelinvel", name="frame_vel", objtype="site", objname="imu")

    ET.indent(tree, space="  ")
    out = ASSETS / "scene_h2x_sim.xml"
    tree.write(out, encoding="unicode")
    print(f"[OK] {out}  motors={len(SDK_ORDER)}")


if __name__ == "__main__":
    main()
