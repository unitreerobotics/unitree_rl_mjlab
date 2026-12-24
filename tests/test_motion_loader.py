import numpy as np
import pytest
import torch

from scripts.csv_to_npz import MotionLoader


def test_two_output_frames_have_angular_velocity(tmp_path):
  path = tmp_path / "short.csv"
  times = np.arange(3) * 0.5
  rows = np.zeros((3, 8))
  rows[:, 0] = times
  rows[:, 5] = np.sin(times / 2)
  rows[:, 6] = np.cos(times / 2)
  np.savetxt(path, rows, delimiter=",")

  loader = MotionLoader(str(path), 2, 2, "cpu")

  assert loader.output_frames == 2
  for _ in range(2):
    state, _ = loader.get_next_state()
    torch.testing.assert_close(state[2], torch.tensor([[1.0, 0.0, 0.0]]))
    torch.testing.assert_close(state[3], torch.tensor([[0.0, 0.0, 1.0]]))


@pytest.mark.parametrize("lines", [(1, 1), (1, 2)])
def test_too_few_frames_for_velocity(tmp_path, lines):
  path = tmp_path / "motion.csv"
  np.savetxt(path, np.tile([0, 0, 0, 0, 0, 0, 1, 0], (4, 1)), delimiter=",")
  with pytest.raises(ValueError, match="at least two"):
    MotionLoader(str(path), 30, 30, "cpu", line_range=lines)
