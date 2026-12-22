"""レポート用の図を作る。出力: figures/*.png"""
import csv
import os

import imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for p in ("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("figures", exist_ok=True)

LABEL = {"A_nominal_stiff": "AIなし\n固い制御", "B_nominal_impedance": "AIなし\nインピーダンス",
         "C_vision_stiff": "AI\n固い制御",
         "F_vision_stiff_search": "AI\n固い制御\n＋探索", "G_vision_impedance_nosearch": "AI\nインピーダンス\n探索なし",
         "D_vision_impedance": "AI\nインピーダンス\n＋探索（提案）", "E_true_impedance": "本当の位置\nインピーダンス"}


def load(name):
    rows = list(csv.DictReader(open(f"results/trials_{name}.csv")))
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    return by


base, shift = load("test"), load("test_shift")

# 図1 成功率
fig, ax = plt.subplots(figsize=(9, 3.9))
names = list(LABEL)
x = np.arange(len(names))
sr = [np.mean([int(r["success"]) for r in base[n]]) * 100 for n in names]
ss = [np.mean([int(r["success"]) for r in shift[n]]) * 100 if n in shift else np.nan for n in names]
ax.bar(x - 0.2, sr, 0.4, label="ふつうのカメラ", color="#4C78A8")
ax.bar(x + 0.2, ss, 0.4, label="カメラの取り付けがずれた場合", color="#F58518")
for i, (a, b) in enumerate(zip(sr, ss)):
    ax.text(i - 0.2, a + 2, f"{a:.0f}", ha="center", fontsize=9)
    if not np.isnan(b):
        ax.text(i + 0.2, b + 2, f"{b:.0f}", ha="center", fontsize=9)
ax.set_xticks(x, [LABEL[n] for n in names], fontsize=9)
ax.set_ylabel("成功率 [%]（各 200 回）")
ax.set_ylim(0, 112)
ax.legend(fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig1_success.png", dpi=200)

# 図2 最大接触力
fig, ax = plt.subplots(figsize=(8, 3.4))
data, labels = [], []
for src, tag in ((base, ""), (shift, "（ずれ）")):
    for n in ("C_vision_stiff", "D_vision_impedance"):
        data.append([max(float(r["max_force"]), 0.1) for r in src[n]])
        labels.append(LABEL[n] + ("\n" + tag if tag else ""))
ax.boxplot(data, showfliers=True)
ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=9)
ax.set_yscale("log")
ax.set_ylabel("差し込み中の最大接触力 [N]")
fig.tight_layout()
fig.savefig("figures/fig2_force.png", dpi=200)

# 図3 推定のずれと、成功までの時間（カメラがずれた場合、AI＋インピーダンス）
fig, ax = plt.subplots(figsize=(8, 3.4))
rs = shift["D_vision_impedance"]
e = np.array([float(r["est_error_mm"]) for r in rs])
t = np.array([float(r["time"]) for r in rs])
ok = np.array([r["success"] == "1" for r in rs])
ax.scatter(e[ok], t[ok], s=14, c="#4C78A8", label="成功")
ax.scatter(e[~ok], t[~ok], s=30, c="#E45756", marker="x", label="失敗（15 秒で打ち切り）")
ax.axvline(0.5, color="gray", ls="--", lw=1)
ax.text(0.58, 4.3, "すき間 0.5 mm", color="gray", fontsize=9)
ax.set_xlabel("AI が当てた穴の位置のずれ [mm]")
ax.set_ylabel("成功までの時間 [s]")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("figures/fig3_error_time.png", dpi=200)

# 図4 動画からの場面（固い制御の失敗と、インピーダンス制御の探索）
r = imageio.get_reader("video/peg_in_hole.mp4")
for name, sec in (("fig4_stiff_fail.png", 41.0), ("fig5_search.png", 47.0), ("fig6_vision.png", 21.0)):
    imageio.imwrite(f"figures/{name}", r.get_data(int(sec * 30)))
print("figures done")
