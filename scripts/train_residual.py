"""調整済みの渦巻き探索を土台に、力覚を見て渦巻きの中心を動かす方策を進化戦略（ES）で学習する。

重みの最後の層を 0 から始めるので、学習前は渦巻き探索とまったく同じ動きになる。
配置の使い分け（すべて g_train）: 0〜95 = 方策を選ぶ評価、48〜143 = 渦巻きの調整、144〜 = 学習。
NOFT=1 で力・トルクの入力を常に 0 にして学習する（力覚が効いているかの比較用）。

    PYTHONPATH=. .venv/bin/python scripts/train_residual.py
"""
import csv, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("N_POOL", "600")
import scripts.train_rl as T  # noqa: E402
from peglab.grasp import run_grasp_episode  # noqa: E402
from peglab.policy import MLPPolicy, SIZES, init_theta  # noqa: E402

SPIRAL = dict(spiral_pitch=0.001, spiral_speed=0.06)     # 学習用の配置 48〜143 で選んだ設定
NOFT = os.environ.get("NOFT") == "1"
ITERS, PAIRS, EPS_PER = int(os.environ.get("ITERS", 120)), int(os.environ.get("PAIRS", 24)), int(os.environ.get("EPS_PER", 6))
SIGMA, LR, LIMIT, N_EVAL = 0.05, 0.02, 15.0, 96
NAME = "residual_noft" if NOFT else "residual"


def rollout(a):
    theta, k = a
    cfg, est, snap = T.snapshot(k)
    if not isinstance(snap, tuple):
        return 0.0, 0, LIMIT, 0.0
    pol = None
    if theta is not None:
        net = MLPPolicy(theta)
        pol = (lambda o: net(dict(o, f=np.zeros(3), tq=np.zeros(3)))) if NOFT else net
    t0 = snap[2]["t"]
    r = run_grasp_episode(cfg, est, release=False, resume=snap, policy=pol, residual=True, time_limit=t0 + LIMIT, **SPIRAL)
    dt = r.time - t0
    return (5.0 if r.success else 0.0) - 0.5 * dt - 0.05 * max(r.max_force - 40.0, 0.0), int(r.success), dt, r.max_force


def stats(p, theta):
    r = np.array(p.map(rollout, [(theta, k) for k in range(N_EVAL)], chunksize=2))
    ok = r[:, 1] == 1
    return dict(eval_reward=float(r[:, 0].mean()), eval_success=float(ok.mean()), eval_time=float(r[:, 2].mean()),
                eval_tsucc=float(np.median(r[ok, 2])) if ok.any() else float("nan"))


def main():
    rng = np.random.default_rng(1)
    theta = init_theta(rng)
    theta[-(SIZES[-2] * SIZES[-1] + SIZES[-1]):] = 0.0
    m, v, curve = np.zeros_like(theta), np.zeros_like(theta), []
    with Pool(os.cpu_count(), initializer=T._init, initargs=(T.make_pool(),)) as p:
        base = stats(p, None)
        print("base", base, "| zero policy", stats(p, theta), flush=True)
        best = base["eval_reward"]
        for it in range(1, ITERS + 1):
            t0 = time.time()
            eps = rng.normal(size=(PAIRS, len(theta)))
            ks = rng.choice(np.arange(144, T.N_POOL), EPS_PER, replace=False)
            res = np.array(p.map(rollout, [(theta + s * SIGMA * e, k) for e in eps for s in (1, -1) for k in ks], chunksize=2))
            flat = res[:, 0].reshape(PAIRS * 2, EPS_PER).mean(1)
            rk = np.empty_like(flat); rk[flat.argsort()] = np.arange(len(flat))
            rk = (rk / (len(flat) - 1) - 0.5).reshape(PAIRS, 2)
            g = ((rk[:, 0] - rk[:, 1])[:, None] * eps).sum(0) / (PAIRS * SIGMA)
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            theta = theta + LR * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
            row = dict(iter=it, reward=float(res[:, 0].mean()), success=float(res[:, 1].mean()), time=float(res[:, 2].mean()), sec=round(time.time() - t0, 1))
            if it % 10 == 0:
                row.update(stats(p, theta))
                if row["eval_reward"] > best:
                    best = row["eval_reward"]; np.savez(f"models/{NAME}.npz", theta=theta, iter=it)
            curve.append(row); print(row, flush=True)
            with open(f"results/{NAME}_curve.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in curve for k in r})); w.writeheader(); w.writerows(curve)


if __name__ == "__main__":
    main()
