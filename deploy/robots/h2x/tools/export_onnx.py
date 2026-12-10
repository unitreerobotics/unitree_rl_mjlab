#!/usr/bin/env python3
"""Export a SuperMimic checkpoint to the deploy policy `policy_motion.onnx`.

Training writes `policy_motion.onnx` into each checkpoint only for small datasets (<= 15000 frames); multi-clip
runs such as `supermimic_H2X/model` save `actor.pt` alone. This script runs the same export as the training
runner, with the environment built on ONE clip so the reference tables baked into the graph stay small. The
deploy controller uses only the `actions` output (it reads the reference from the npz), so any clip works.

Run it with the training environment, from supermimic_H2X/supermimic after `source ../env.sh`:

  $PY ../../deploy/robots/h2x/tools/export_onnx.py \
      --checkpoint ../model --clip ../data/100STYLE_March_FR.npz \
      --output ../../deploy/robots/h2x/config/policy/supermimic/my_policy/exported/policy_motion.onnx

`--checkpoint` is a directory holding `actor.pt` and `world_model.pt`, with `run_config.json` in it or two
levels up (`logs/<task>/<run>/checkpoints/model_<iter>`).
"""

import argparse
import json
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.exporter import _export_motion, _SingleEncoderOnnx
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.utils.local_run import WORLD_MODEL_FILE, load_run_config


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", required=True, help="checkpoint dir with actor.pt and world_model.pt")
  ap.add_argument("--clip", required=True, help="one motion .npz (only baked into the unused reference outputs)")
  ap.add_argument("--output", required=True, help="output .onnx path")
  ap.add_argument("--task", default="SuperMimic-GenCoord-H2X")
  args = ap.parse_args()

  ckpt = Path(args.checkpoint).resolve()
  out = Path(args.output).resolve()
  run_dir = next((d for d in (ckpt, ckpt.parent, ckpt.parent.parent) if (d / "run_config.json").exists()), None)
  if run_dir is None:
    raise SystemExit(f"run_config.json not found in {ckpt} or two levels up")
  run_config = load_run_config(run_dir)
  run_name = json.loads((run_dir / "run_config.json").read_text()).get("runner_cfg", {}).get("run_name") or run_dir.name
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.commands["motion"].motion_file = str(Path(args.clip).resolve())
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  runner_cfg = load_runner_cfg(run_config)
  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(ckpt / WORLD_MODEL_FILE, map_location=device))
  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(ckpt / "actor.pt", map_location=device))
  actor.eval()
  num_actions = env.unwrapped.action_manager.total_action_dim
  term_widths = wm.representation.proprio_term_widths(num_actions)

  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.parent / "_export_tmp"
  tmp.mkdir(exist_ok=True)
  _export_motion(actor, env.unwrapped, str(tmp), f"{run_name}/{ckpt.name}", "policy_motion.onnx", term_widths)
  (tmp / "policy_motion.onnx").replace(out)
  tmp.rmdir()
  print(f"[export] wrote {out}")

  # Compare the ONNX graph with the torch actor on random observations.
  ref = _SingleEncoderOnnx(actor, "motion", term_widths).cpu().eval()
  xs = np.random.default_rng(0).normal(size=(8, ref.input_size)).astype(np.float32)
  with torch.no_grad():
    want = ref(torch.from_numpy(xs)).numpy()
  try:
    import onnxruntime as ort
  except ImportError:
    print("[export] onnxruntime not installed; skipped the ONNX vs torch check")
  else:
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = np.concatenate(
      [sess.run(["actions"], {"obs": x[None], "time_step": np.zeros((1, 1), np.float32)})[0] for x in xs]
    )
    diff = float(np.abs(got - want).max())
    print(f"[export] obs width {ref.input_size}, ONNX vs torch max|diff| = {diff:.2e}", "OK" if diff < 1e-4 else "MISMATCH")
  env.close()


if __name__ == "__main__":
  main()
