#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/MonteCarloTreeSearch:$SCRIPT_DIR/TFTSet4Gym${PYTHONPATH:+:$PYTHONPATH}"

TFT_CONDA_BIN="/home/lobo/miniconda3/envs/TFT/bin"
if [ -d "$TFT_CONDA_BIN" ]; then
    export PATH="$TFT_CONDA_BIN:$PATH"
fi

if [ "$1" = "python" ] || [ "$1" = "python3" ]; then
    if [ -x "$TFT_CONDA_BIN/python" ]; then
        shift
        set -- "$TFT_CONDA_BIN/python" "$@"
    fi
fi

# Only export PYTHON_GIL=0 if the resolved Python binary supports free-threading
if [ -n "$1" ] && PYTHON_GIL=0 "$1" -c "pass" >/dev/null 2>&1; then
    export PYTHON_GIL=0
fi

exec "$@"
