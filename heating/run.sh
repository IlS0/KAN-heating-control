#!/usr/bin/env bash
# Run from the repository root with tatneft active or TATNEFT_PYTHON set.
set -eu
mkdir -p data/runtime/{tmp,cache,matplotlib}
export TZ=Asia/Novosibirsk TMPDIR="$PWD/data/runtime/tmp" XDG_CACHE_HOME="$PWD/data/runtime/cache"
export MPLCONFIGDIR="$PWD/data/runtime/matplotlib" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/data/runtime/packages"
export LD_LIBRARY_PATH="$PWD/data/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -z "${TATNEFT_PYTHON:-}" && "${CONDA_DEFAULT_ENV:-}" != tatneft ]]; then
    echo "Activate tatneft or set TATNEFT_PYTHON to its Python executable." >&2
    exit 1
fi
exec "${TATNEFT_PYTHON:-python}" -B -m "$@"
