"""つかんで差し込む場面の評価。保存した AI の推定値を使うので、描画も PyTorch も要らない。

    TEST=g_test_shift CONDS=stiff,spiral PYTHONPATH=. .venv/bin/python scripts/grasp_eval.py
出力: results/g_trials_<TEST>.csv（同じ試行・やり方の行は上書き）
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.grasp import SUCCESS_DEPTH, run_grasp_episode  # noqa: E402
from peglab.scene_grasp import config_from_row  # noqa: E402

TIME_LIMIT = float(os.environ.get("TIME_LIMIT", 30))


TUNED = dict(spiral_pitch=0.0008, spiral_speed=0.13)     # g_train の 240〜431 で選んだ設定
# 名前: (制御, 渦巻きの設定, 触覚の方策, 中心を動かす速さの設定)
CONDS = {
    "stiff": ("stiff", {}, None, None),                      # 固い位置制御で、推定した位置へ押し込む
    "spiral": ("compliant", {}, None, None),                 # 柔らかい制御＋渦巻き（調整前）
    "spiral_tuned": ("compliant", TUNED, None, None),        # 柔らかい制御＋渦巻き（調整後）
    "touch_noft": ("compliant", TUNED, "touch_noft", dict(gain=5, v_max=0.03)),  # 力覚を隠して学習した方策
    "touch": ("compliant", TUNED, "touch", dict(gain=10, v_max=0.05)),           # 触れた感触から穴の位置を当てる方策
}


def make_policy(name, ctl, seed):
    """センサーの雑音は試行の番号で決まる（やり方が違っても同じ種）。"""
    if name is None:
        return None
    from peglab.touch import TouchNet, TouchPolicy
    return TouchPolicy(TouchNet(f"models/{name}.npz"), seed=seed, **ctl)


def one(args):
    test, i, cond = args
    cfg = config_from_row(np.load(f"data/{test}.npz")["cfgs"][i])
    e = np.load(f"results/g_est_{test}.npz")
    est = dict(peg_xy=e["peg_xy"][i], peg_yaw=float(e["peg_yaw"][i]), hole_xy=e["hole_xy"][i])
    mode, spiral, pol, ctl = CONDS[cond]
    r = run_grasp_episode(cfg, est, mode=mode, time_limit=TIME_LIMIT, policy=make_policy(pol, ctl, 1_000_000 + i),
                          residual=True, release=True, **spiral,
                          insert_kp_rot=float(os.environ.get("KROT", 300)), insert_kp_lat=float(os.environ.get("KLAT", 1200)))
    lg = r.log
    t_search = next((t for t, st in zip(lg["t"], lg["stage"]) if st in ("search", "insert") or (mode == "stiff" and st == "descend")), r.time)
    t_in = next((t for t, st in zip(lg["t"], lg["stage"]) if st == "release"), r.time)     # 奥まで入った時刻
    kept = r.success and r.final_depth >= SUCCESS_DEPTH                                    # 手を離したあとも入ったままか
    return dict(trial=i, search_time=round(t_in - t_search, 3), cond=cond, success=int(kept), inserted=int(r.success), grasped=int(r.grasped), stage=r.stage,
                time=round(t_in, 3), max_force=round(r.max_force, 2), end_force=round(r.end_force, 2),
                in_hand_offset_mm=round(r.in_hand_offset_mm, 3), in_hand_tilt_deg=round(r.in_hand_tilt_deg, 3),
                hole_err_mm=round(float(np.linalg.norm(est["hole_xy"] - np.array(cfg.hole_xy)) * 1000), 3),
                peg_err_mm=round(float(np.linalg.norm(est["peg_xy"] - np.array(cfg.peg_xy)) * 1000), 3),
                final_depth_mm=round(r.final_depth * 1000, 2))


def main():
    test = os.environ.get("TEST", "g_test")
    conds = os.environ.get("CONDS", ",".join(CONDS)).split(",")
    n = int(os.environ.get("N", len(np.load(f"data/{test}.npz")["cfgs"])))
    jobs = [(test, i, c) for i in range(n) for c in conds]
    t0 = time.time()
    with Pool(int(os.environ.get("PROCS", os.cpu_count()))) as p:
        rows = p.map(one, jobs, chunksize=2)
    path = f"results/g_trials_{test}.csv"
    old = []
    if os.path.exists(path):
        keep = {(r["trial"], r["cond"]) for r in rows}
        old = [r for r in csv.DictReader(open(path)) if (int(r["trial"]), r["cond"]) not in keep]
    allr = old + rows
    allr.sort(key=lambda r: (int(r["trial"]), r["cond"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(allr)
    for c in conds:
        rs = [r for r in rows if r["cond"] == c]
        print(f"{test} {c}: 成功 {np.mean([r['success'] for r in rs]):.3f}  つかめた {np.mean([r['grasped'] for r in rs]):.3f}  "
              f"最大力 中央 {np.median([r['max_force'] for r in rs]):.1f} N  時間 中央 {np.median([r['time'] for r in rs if r['success']] or [np.nan]):.1f} s  探し始めてから {np.median([r['search_time'] for r in rs if r['success']] or [np.nan]):.2f} s")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
