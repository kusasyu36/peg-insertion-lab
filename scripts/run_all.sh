#!/bin/zsh
# 画像づくり → AI の学習 → 7つのやり方の比較（ふつうのカメラ／カメラのずれ）→ 失敗の分析 → 数字のまとめ
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
.venv/bin/python scripts/render_dataset.py
.venv/bin/python scripts/train_vision.py
TEST=test .venv/bin/python scripts/evaluate.py
TEST=test_shift .venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/analyze_failures.py
.venv/bin/python scripts/summarize.py
