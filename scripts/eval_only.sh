#!/bin/zsh
# 学習済みの AI を使い、評価からやり直す（画像づくりと学習は飛ばす）
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
TEST=test .venv/bin/python scripts/evaluate.py
TEST=test_shift .venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/analyze_failures.py
.venv/bin/python scripts/summarize.py
