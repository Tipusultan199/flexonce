#!/usr/bin/env bash
# One-time setup: a Python environment in this folder (.venv), then the tests. About 10 minutes.
#
#   bash hpc/setup_env.sh
#   PYTHON=python3.11 bash hpc/setup_env.sh        choose the Python (3.10 or newer)
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh        choose the PyTorch build
{
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
unset PYTHONPATH  # packages of other Python versions must not leak in
export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1  # no second copy of several GB in ~/.cache

works() { "$1" -c 'import sys, ctypes, ssl; assert sys.version_info >= (3, 10)' 2> /dev/null; }
if [ -z "${PYTHON:-}" ]; then
    for PYTHON in python3 python3.13 python3.12 python3.11 python3.10 python3.14; do works "$PYTHON" && break; done
fi
works "$PYTHON" || {
    echo "This needs Python 3.10 or newer, found only: $(python3 --version 2>&1 || true)"
    echo "Look for a newer one with:  module avail python    then for example:  module load python/3.11    and run this again."
    exit 1
}
echo "== 1/3 Python environment (.venv), $("$PYTHON" --version)"
if ! .venv/bin/python -m pip --version > /dev/null 2>&1; then
    if ! "$PYTHON" -m venv .venv > logs/venv.txt 2>&1; then
        # some systems ship Python without the part that puts pip into a new environment
        rm -rf .venv
        "$PYTHON" -m venv --without-pip .venv
        curl -fsSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python - --quiet
    fi
fi
.venv/bin/python -m pip install --quiet --upgrade pip

# The newest PyTorch needs a recent GPU driver. Older drivers get a PyTorch build that still supports them.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -n 1 | cut -d. -f1 || true)
case $DRIVER in "" | *[!0-9]*) DRIVER=none ;; esac  # without a GPU nvidia-smi answers "No devices were found"
if [ "$DRIVER" = none ]; then
    echo "   NOTE: this session has no GPU. The setup goes on, but the comparison networks need a session with 1 GPU."
elif [ -z "${TORCH_INDEX:-}" ]; then
    if [ "$DRIVER" -lt 525 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu118
    elif [ "$DRIVER" -lt 580 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu126; fi
fi
echo "   GPU driver $DRIVER, PyTorch from ${TORCH_INDEX:-PyPI}"
echo "== 2/3 packages (PyTorch and others, about 6 GB; quiet for several minutes)"
if [ -n "${TORCH_INDEX:-}" ]; then .venv/bin/python -m pip install --quiet torch --index-url "$TORCH_INDEX"
else .venv/bin/python -m pip install --quiet torch; fi
.venv/bin/python -m pip install --quiet -e . pytest
# an extra: the study also runs without it (no ONNX file), so a failure here is not fatal
.venv/bin/python -m pip install --quiet -e ".[export]" || echo "   WARNING: ONNX did not install; the study will not write an ONNX file"

echo "== 3/3 tests on made-up data (about 3 minutes)"
export OMP_NUM_THREADS=2 MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/cache/matplotlib}
mkdir -p "$MPLCONFIGDIR"
ONNX=tests/test_networks.py::test_the_onnx_file_gives_the_same_vectors
# two parts that do not depend on each other, at the same time
WHOLE="tests/test_pipeline.py tests/test_demo.py tests/test_followup.py"  # they share one run of the whole study
.venv/bin/python -m pytest -q -p no:cacheprovider $WHOLE > logs/tests-study.txt 2>&1 & STUDY=$!
GOOD=yes
.venv/bin/python -m pytest -q -p no:cacheprovider tests ${WHOLE//tests/--ignore=tests} --deselect "$ONNX" || GOOD=no
wait $STUDY || GOOD=no
tail -n 25 logs/tests-study.txt
if [ $GOOD = no ]; then
    echo
    echo "Some tests failed. Please send the lines above before starting the study."
    exit 1
fi
.venv/bin/python -m pytest -q -p no:cacheprovider "$ONNX" || echo "   NOTE: the ONNX export did not work here. The study does not need it."
echo
.venv/bin/flexonce check || true
echo
echo "Setup done. Next:  bash hpc/run_here.sh"
exit
}
