"""穴を探す動きを、進化戦略（Evolution Strategies, OpenAI-ES）で学習する。NumPy と MuJoCo だけで動く。

学習の場面: 学習用の配置（g_train）に、カメラの取り付けのずれを想定した推定のずれを人工的に足す。
  ・穴と棒の推定に、共通のずれ δ（大きさ 0〜6 mm、向きはばらばら）を足す（カメラがずれると両方が同じ向きにずれるため）
  ・それぞれに独立の小さなずれ（標準偏差 0.4 mm）と、向きのずれ（標準偏差 0.5°）を足す
試験の配置（g_test, g_test_shift）と、その本物の AI の推定値は、学習にも調整にも使わない。

1 回の試行は「穴の上で下ろし始める瞬間」から始める（つかんで運ぶところまでは毎回同じなので、状態を保存して使い回す）。
報酬: 入れば +10、入るまでの時間 1 秒ごとに −0.3、最大接触力が 40 N を超えた分 1 N ごとに −0.05、
      入らなかったときは、最後に棒の先が穴の中心から離れていた距離 1 mm ごとに −0.5。
      この距離は学習の採点にだけ使い、方策の入力には入れない（方策が見るのは力覚センサーと手先の動きだけ）。

    PYTHONPATH=. .venv/bin/python scripts/train_rl.py
出力: models/rl_search.npz（方策の重み）、results/rl_curve.csv（学習曲線）
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.grasp import run_grasp_episode  # noqa: E402
from peglab.policy import MLPPolicy, init_theta, n_params  # noqa: E402
from peglab.scene_grasp import config_from_row  # noqa: E402

SEARCH_LIMIT = 15.0
N_POOL = int(os.environ.get("N_POOL", 240))
ITERS = int(os.environ.get("ITERS", 200))
PAIRS = int(os.environ.get("PAIRS", 24))          # 対になった摂動の数（母集団は 2 倍）
EPS_PER = int(os.environ.get("EPS_PER", 4))       # 1 つの方策を何個の配置で試すか
SIGMA = 0.04
OUT = os.environ.get("OUT", "models/rl_search.npz")
CURVE = os.environ.get("CURVE", "results/rl_curve.csv")
LR = 0.02

_cache = {}
_pool_cfg = None


def make_pool(seed=0):
    rng = np.random.default_rng(seed)
    cfgs = np.load("data/g_train.npz")["cfgs"]
    out = []
    for k in range(N_POOL):
        r = cfgs[k]
        delta = rng.uniform(0, 0.006) * (lambda a: np.array([np.cos(a), np.sin(a)]))(rng.uniform(0, 2 * np.pi))
        est = dict(hole_xy=r[0:2] + delta + rng.normal(0, 0.0004, 2),
                   peg_xy=r[2:4] + delta + rng.normal(0, 0.0004, 2),
                   peg_yaw=float(r[4] + np.radians(rng.normal(0, 0.5))))
        out.append((r, est))
    return out


def _init(pool):
    global _pool_cfg
    _pool_cfg = pool


def snapshot(k):
    if k not in _cache:
        r, est = _pool_cfg[k]
        cfg = config_from_row(r)
        _cache[k] = (cfg, est, run_grasp_episode(cfg, est, snapshot=True))
    return _cache[k]


def rollout(args):
    theta, k = args
    cfg, est, snap = snapshot(k)
    if not isinstance(snap, tuple):       # つかめなかった配置
        return 0.0, 0, SEARCH_LIMIT, 0.0
    pol = None if theta is None else MLPPolicy(theta)
    t0 = snap[2]["t"]
    r = run_grasp_episode(cfg, est, release=False, resume=snap, policy=pol, time_limit=t0 + SEARCH_LIMIT)
    dt = r.time - t0
    rew = ((10.0 if r.success else -0.5 * min(r.final_lateral_mm, 10.0))
           - 0.3 * dt - 0.05 * max(r.max_force - 40.0, 0.0))
    return rew, int(r.success), dt, r.max_force


def main():
    rng = np.random.default_rng(0)
    pool_cfg = make_pool()
    theta = init_theta(rng) * 0.5
    if os.environ.get("INIT"):
        theta = np.load(os.environ["INIT"])["theta"]
    m_adam, v_adam = np.zeros_like(theta), np.zeros_like(theta)
    os.makedirs("models", exist_ok=True)
    curve = []
    with Pool(os.cpu_count(), initializer=_init, initargs=(pool_cfg,)) as p:
        base = p.map(rollout, [(None, k) for k in range(N_POOL)], chunksize=4)   # 渦巻き探索での成績（比較用）
        print(f"渦巻き探索（学習用の配置）: 成功 {np.mean([b[1] for b in base]):.3f}  時間 {np.mean([b[2] for b in base]):.2f} s", flush=True)
        best = -1e9
        for it in range(ITERS):
            t0 = time.time()
            eps = rng.normal(size=(PAIRS, len(theta)))
            ks = rng.choice(N_POOL, EPS_PER, replace=False)
            jobs = [(theta + s * SIGMA * e, k) for e in eps for s in (1, -1) for k in ks]
            res = np.array(p.map(rollout, jobs, chunksize=2))
            R = res[:, 0].reshape(PAIRS, 2, EPS_PER).mean(axis=2)
            # 順位に変換してから差をとる（外れ値に強くする）
            flat = R.ravel()
            ranks = np.empty_like(flat)
            ranks[flat.argsort()] = np.arange(len(flat))
            ranks = (ranks / (len(flat) - 1) - 0.5).reshape(PAIRS, 2)
            g = ((ranks[:, 0] - ranks[:, 1])[:, None] * eps).sum(0) / (PAIRS * SIGMA)
            g -= 0.005 * theta / SIGMA                         # 重みを小さく保つ
            m_adam = 0.9 * m_adam + 0.1 * g
            v_adam = 0.999 * v_adam + 0.001 * g * g
            theta = theta + LR * (m_adam / (1 - 0.9 ** (it + 1))) / (np.sqrt(v_adam / (1 - 0.999 ** (it + 1))) + 1e-8)
            row = dict(iter=it + 1, reward=float(res[:, 0].mean()), success=float(res[:, 1].mean()),
                       time=float(res[:, 2].mean()), force=float(np.median(res[:, 3])), sec=round(time.time() - t0, 1))
            if (it + 1) % 10 == 0:      # 決まった 48 個の配置で、今の方策そのものを確かめる
                ev = np.array(p.map(rollout, [(theta, k) for k in range(48)], chunksize=2))
                row.update(eval_success=float(ev[:, 1].mean()), eval_time=float(ev[:, 2].mean()), eval_reward=float(ev[:, 0].mean()))
                if row["eval_reward"] > best:
                    best = row["eval_reward"]
                    np.savez(OUT, theta=theta, iter=it + 1)
            curve.append(row)
            print(row, flush=True)
            with open(CURVE, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in curve for k in r}))
                w.writeheader()
                w.writerows(curve)


if __name__ == "__main__":
    print("parameters", n_params(), flush=True)
    main()
