#!/bin/zsh
# 図 → 動画 → 動画から場面の写真 → レポート。画面の描画が要る。
#   ACCOUNT=<アカウント名> zsh scripts/grasp_finish.sh
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
.venv/bin/python scripts/grasp_figures.py
.venv/bin/python scripts/grasp_video.py
.venv/bin/python - <<'PY'
import imageio
from PIL import Image
r = imageio.get_reader("video/grasp_insert.mp4")
o = Image.new("RGB", (4 * 440, 440), "white")
for k, n in enumerate((95, 165, 290, 350)):          # つかむ、運ぶ、探す、離す のコマ（題の 105 コマのあと）
    im = Image.fromarray(r.get_data(105 + n)).crop((170, 64, 610, 504))
    o.paste(im.resize((434, 434)), (k * 440 + 3, 3))
o.save("figures/scene.png")
PY
.venv/bin/python scripts/grasp_report.py
cp video/grasp_insert.mp4 "video/PAI最終課題_${ACCOUNT:-account}.mp4"
echo "できました: video/ と report/ を見てください"
