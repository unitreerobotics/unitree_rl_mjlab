import numpy as np
import pytest
import torch

from scripts.csv_to_npz import MotionLoader


@pytest.mark.parametrize(
  ("frames", "input_fps", "output_fps", "expected"),
  [(8, 50, 50, 7), (126, 30, 30, 125), (8, 25, 50, 14), (8, 30, 25, 6)],
)
def test_motion_times_exclude_the_duration(
  tmp_path, frames, input_fps, output_fps, expected
):
  path = tmp_path / "linear.csv"
  rows = np.zeros((frames, 8))
  rows[:, 0] = np.arange(frames) / input_fps
  rows[:, 6] = 1
  np.savetxt(path, rows, delimiter=",")

  loader = MotionLoader(str(path), input_fps, output_fps, "cpu")

  assert loader.output_frames == expected
  torch.testing.assert_close(
    loader.motion_base_poss[:, 0], torch.arange(expected) / output_fps
  )
