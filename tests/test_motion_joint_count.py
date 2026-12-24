from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from scripts.csv_to_npz import run_sim


@pytest.mark.parametrize(("joints", "columns"), [(29, 1), (23, 1), (29, 23), (23, 29)])
def test_reject_wrong_joint_count_before_reset(tmp_path, joints, columns):
  path = tmp_path / "motion.csv"
  rows = np.zeros((8, 7 + columns))
  rows[:, 6] = 1.0
  np.savetxt(path, rows, delimiter=",")
  scene = MagicMock()
  scene["robot"].find_joints.return_value = (list(range(joints)), [])
  scene.reset.side_effect = AssertionError("invalid motion reached scene.reset()")

  with pytest.raises(ValueError, match=rf"expected {joints} joint.*got {columns}"):
    run_sim(
      sim=SimpleNamespace(device="cpu"),
      scene=scene,
      joint_names=[f"joint_{i}" for i in range(joints)],
      input_file=str(path),
      input_fps=30,
      output_fps=30,
      output_path=str(tmp_path / "motion.npz"),
      render=False,
      line_range=None,
    )
  scene.reset.assert_not_called()
  assert not (tmp_path / "motion.npz").exists()
