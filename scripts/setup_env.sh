#!/usr/bin/env bash
# The conda environment "apexio" with exactly the pinned versions (Linux x86_64).
#   bash scripts/setup_env.sh           # everything: requirements/all.txt (inference, training incl. deepspeed, lint and tests)
#   bash scripts/setup_env.sh deploy    # only what serving needs: requirements/deploy.txt (same versions, fewer packages)
# Python, pip and setuptools are pinned here; every other package is pinned in the lock, installed
# without a resolver (--no-deps), from wheels only: nothing is built except the sdist-only ones (antlr4, pwinput, deepspeed; its CUDA ops compile on first use).
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=apexio
case ${1:-all} in
  all) LOCK=requirements/all.txt ;;
  deploy) LOCK=requirements/deploy.txt ;;
  *) echo "usage: bash scripts/setup_env.sh [deploy]" >&2; exit 2 ;;
esac
command -v conda >/dev/null || { echo "conda not found: install Miniforge (https://conda-forge.org/download/) first" >&2; exit 1; }
if conda env list | awk '{print $1}' | grep -qx "$NAME"; then
  echo "conda environment '$NAME' exists: remove it first: conda env remove -n $NAME" >&2
  exit 1
fi

# conda-forge only: the default channels need an Anaconda terms-of-service acceptance
conda create -y -n "$NAME" --override-channels -c conda-forge python=3.11.18 pip=26.2.2 setuptools=84.2.1
# a sourced ROS puts its Python 3.10 packages on PYTHONPATH, and every Python 3.11 reads ~/.local's (pip install
# --user): either breaks imports, pytest plugins and the deepspeed build here (a user-site torch did)
export PYTHONNOUSERSITE=1
conda env config vars set -n "$NAME" PYTHONPATH= PYTHONNOUSERSITE=1
run() { conda run -n "$NAME" --no-capture-output "$@"; }
run pip install --no-deps --no-build-isolation --only-binary=:all: \
  --no-binary=antlr4-python3-runtime,pwinput,deepspeed -r "$LOCK"
run pip install --no-deps --no-build-isolation -e packages/apexio -e packages/apexio-peraction
run pip check
echo "done: conda activate $NAME"
