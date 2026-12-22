"""4つのやり方を、同じ 200 個の穴の位置で比べる。

  A. だいたいの位置 + 固い位置制御
  B. だいたいの位置 + インピーダンス制御（渦巻き探索つき）
  C. AI の推定位置 + 固い位置制御
  D. AI の推定位置 + インピーダンス制御（渦巻き探索つき）
  F. AI の推定位置 + 固い制御 + 渦巻き探索（探索だけの効果を見る）
  G. AI の推定位置 + インピーダンス制御、探索なし（柔らかさだけの効果を見る）
参考として、本当の位置を渡した場合（E）も測る。

    PYTHONPATH=. .venv/bin/python scripts/evaluate.py
出力: results/trials_<試験名>.csv, results/summary_<試験名>.md
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.control import PARK_Q  # noqa: E402
from peglab.episode import run_episode  # noqa: E402
from peglab.scene import NOMINAL_HOLE, config_from_row  # noqa: E402
from peglab.vision import HoleEstimator  # noqa: E402

TIME_LIMIT = 15.0


cfg_from_row = config_from_row


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    test_name = os.environ.get("TEST", "test")
    te = np.load(f"data/{test_name}.npz")
    est = HoleEstimator()
    n = int(os.environ.get("N", len(te["xy"])))
    os.makedirs("results", exist_ok=True)
    conds = {
        "A_nominal_stiff": ("nominal", "stiff"),
        "B_nominal_impedance": ("nominal", "compliant"),
        "C_vision_stiff": ("vision", "stiff"),
        "D_vision_impedance": ("vision", "compliant"),
        "E_true_impedance": ("true", "compliant"),
        "F_vision_stiff_search": ("vision", "stiff_search"),
        "G_vision_impedance_nosearch": ("vision", "compliant_nosearch"),
    }
    only = os.environ.get("CONDS")
    if only:
        conds = {k: v for k, v in conds.items() if k[0] in only.split(",")}
    rows = []
    t0 = time.time()
    for i in range(n):
        cfg = cfg_from_row(te["cfgs"][i])
        vis = est(te["imgs"][i])
        guesses = {"nominal": NOMINAL_HOLE, "vision": vis, "true": np.array(cfg.hole_xy)}
        for name, (src, mode) in conds.items():
            r = run_episode(cfg, guesses[src], mode, time_limit=TIME_LIMIT, start_q=PARK_Q)
            rows.append(dict(trial=i, cond=name, success=int(r.success), time=round(r.time, 3),
                             max_force=round(r.max_force, 2), est_error_mm=round(r.est_error_mm, 3),
                             final_depth_mm=round(r.final_depth * 1000, 2),
                             end_force=round(r.end_force, 2), max_tilt_deg=round(r.max_tilt_deg, 1),
                             spiral_radius_mm=round(r.spiral_radius_mm, 2),
                             est_x=round(float(guesses[src][0]), 6), est_y=round(float(guesses[src][1]), 6),
                             hole_x=round(cfg.hole_xy[0], 6), hole_y=round(cfg.hole_xy[1], 6)))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n}  {time.time() - t0:.0f} s", flush=True)

    with open(f"results/trials_{test_name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["| やり方 | 成功率 | 95%信頼区間 | 成功までの時間 中央値 [s] | 最大接触力 中央値 [N] | 最後の1秒の力 中央値 [N] | 位置の誤差 中央値 [mm] |",
             "|---|---|---|---|---|---|---|"]
    for name in conds:
        rs = [r for r in rows if r["cond"] == name]
        k = sum(r["success"] for r in rs)
        lo, hi = wilson(k, len(rs))
        ts = [r["time"] for r in rs if r["success"]]
        lines.append(f"| {name} | {k}/{len(rs)} = {k / len(rs):.1%} | {lo:.1%}〜{hi:.1%} | "
                     f"{np.median(ts) if ts else float('nan'):.2f} | {np.median([r['max_force'] for r in rs]):.1f} | "
                     f"{np.median([r['end_force'] for r in rs]):.1f} | "
                     f"{np.median([r['est_error_mm'] for r in rs]):.2f} |")
    e = np.array([r["est_error_mm"] for r in rows if r["cond"] == "D_vision_impedance"])
    lines.append("")
    lines.append(f"AI の推定誤差: 平均 {e.mean():.2f} mm、中央 {np.median(e):.2f} mm、95% {np.percentile(e, 95):.2f} mm、最大 {e.max():.2f} mm（穴とのすき間は片側 0.5 mm）")
    open(f"results/summary_{test_name}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
