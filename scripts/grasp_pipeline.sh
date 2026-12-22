#!/bin/zsh
# つかんで差し込む場面: 画像づくり → AI の学習 → 推定値の保存（ここまで画面の描画と PyTorch が要る）
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
.venv/bin/python scripts/grasp_render.py
.venv/bin/python scripts/grasp_train.py
.venv/bin/python scripts/grasp_estimate.py
