#!/usr/bin/env bash
# One command for Part B (Git Bash on Windows, or any POSIX shell):
#   bash tools/run_part_b.sh            # uses extension/restricted_model/
#   bash tools/run_part_b.sh --model-dir <dir> [--runs n] [take folders...]
# Runs the test suites first, then tools/run_part_b.js. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python; fi

echo "== Python tests"
"$PY" -m pytest -q tests
echo "== JavaScript tests"
node --test tests/segment_caption.test.js tests/replay.test.js tests/run_part_b.test.js
echo "== Part B checks"
node tools/run_part_b.js "$@"
