#!/usr/bin/env bash
# Run from the repository root.
set -eu
mkdir -p data/runtime/{tmp,cache,matplotlib}
export TZ=Asia/Novosibirsk TMPDIR="$PWD/data/runtime/tmp" XDG_CACHE_HOME="$PWD/data/runtime/cache"
export MPLCONFIGDIR="$PWD/data/runtime/matplotlib" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/data/runtime/packages"
export LD_LIBRARY_PATH="$PWD/data/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "${TATNEFT_PYTHON:-python}" -B -m "$@"
