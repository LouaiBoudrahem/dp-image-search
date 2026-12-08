#!/usr/bin/env bash
# Mac / Linux equivalent of run_all.bat: the 6 training runs
# (3 seeds pretrained + 3 seeds from scratch).
# Usage: ./run_all.sh            (uses the python of the active environment)
#        PYTHON=.venv/bin/python ./run_all.sh
set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
for s in 0 1 2; do "$PYTHON" train.py --seed "$s"; done
for s in 0 1 2; do "$PYTHON" train.py --scratch --seed "$s"; done
echo "ALL DONE. Results are in results.csv"
