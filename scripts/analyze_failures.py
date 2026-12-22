"""提案手法（D）が失敗した試行を、打ち切り時間を 60 秒に延ばしてやり直し、原因を調べる。
描画も AI も使わない（評価の CSV に保存した推定位置をそのまま使う）。
出力: results/failure_analysis.json
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.control import PARK_Q  # noqa: E402
from peglab.episode import run_episode  # noqa: E402
from peglab.scene import config_from_row as cfg_from_row  # noqa: E402


def main():
    out = {}
    for test in ("test", "test_shift"):
        path = f"results/trials_{test}.csv"
        if not os.path.exists(path):
            continue
        cfgs = np.load(f"data/{test}.npz")["cfgs"]
        rows = [r for r in csv.DictReader(open(path)) if r["cond"] == "D_vision_impedance"]
        fails = [r for r in rows if r["success"] == "0"]
        items = []
        for r in fails:
            cfg = cfg_from_row(cfgs[int(r["trial"])])
            est = (float(r["est_x"]), float(r["est_y"]))
            long = run_episode(cfg, est, "compliant", time_limit=60.0, start_q=PARK_Q)
            items.append(dict(trial=int(r["trial"]), est_error_mm=float(r["est_error_mm"]),
                              radius_at_15s_mm=float(r["spiral_radius_mm"]),
                              success_60s=bool(long.success), time_60s=round(long.time, 2),
                              radius_60s_mm=round(long.spiral_radius_mm, 2), end_force_60s=round(long.end_force, 1)))
            print(test, items[-1], flush=True)
        n_short = sum(1 for it in items if it["radius_at_15s_mm"] < it["est_error_mm"])
        out[test] = dict(n_fail=len(fails), n_success_if_60s=sum(it["success_60s"] for it in items),
                         n_radius_short=n_short, items=items)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/failure_analysis.json", "w"), ensure_ascii=False, indent=1)
    print({k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in out.items()})


if __name__ == "__main__":
    main()
