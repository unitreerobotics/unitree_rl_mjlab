#!/usr/bin/env bash
# Source from anywhere: `source env.sh`. Points Python at the two repositories of
# this folder (PYTHONPATH precedes any editable install) and sets $PY.
H2X_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export H2X_ROOT
# Optional machine-specific overrides (e.g. PY pointing to an existing venv).
[ -f "$H2X_ROOT/env.local.sh" ] && source "$H2X_ROOT/env.local.sh"
export PY="${PY:-$H2X_ROOT/supermimic/.venv/bin/python}"
export PYTHONPATH="$H2X_ROOT/supermimic/src:$H2X_ROOT/mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-disable}"
