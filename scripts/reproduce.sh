#!/usr/bin/env bash
# From a clean clone, inside WSL2 Ubuntu:   uv sync --frozen && bash scripts/reproduce.sh
# Downloads Tiny Shakespeare (about 1.1 MB, raw.githubusercontent.com/karpathy/char-rnn) on first use.
# Tuning (12 trials + confirmation of the best 3 on 2 more seeds) and final runs for the 24 arms, then the analysis.
# results/borrowed/ (final runs of E000029) is needed only for the protocol check in the analysis.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
uv run --frozen python -m src.main --stage tune
uv run --frozen python -m src.main --stage final
uv run --frozen python scripts/analyze.py
# Optional: the lab repository sums the run times with tools/sum_runtime.py; here the runs are in logs/runs.jsonl.
if [ -f ../../tools/sum_runtime.py ]; then python3 ../../tools/sum_runtime.py "$(basename "$PWD")"; fi