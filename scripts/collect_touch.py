"""触覚の推定ネットワークの学習データを、自分の動きで集め直しながら学習をくり返す（DAgger）。

学習用の配置（g_train 144〜599）に人工の推定のずれ（train_rl.make_pool、種 100〜105）を足して使う。
0〜95（種 0）は、くり返しのうちどれを使うかを選ぶためだけに使う。
正解（棒の先と穴のずれ）はシミュレーターから取る。動かすときには使わない。

    PYTHONPATH=. .venv/bin/python scripts/collect_touch.py
出力: data/touch_*.npz, models/touch.npz, models/touch_noft.npz
"""
import os
import sys
import time
from multiprocessing import Pool
import mujoco
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("N_POOL", "600")
import scripts.train_rl as T  # noqa: E402
from peglab.grasp import run_grasp_episode  # noqa: E402
from peglab.scene_grasp import build_xml, config_from_row  # noqa: E402
from peglab.touch import EVERY, TouchNet, TouchPolicy  # noqa: E402
from scripts.train_touch import train  # noqa: E402

SPIRAL = dict(spiral_pitch=0.0008, spiral_speed=0.13)
KEEP, LIMIT = 250, 10.0
CTL = dict(gain=5.0, v_max=0.03)
JOBS = SNAPS = None


def _init(jobs, snaps=None):
    global JOBS, SNAPS
    JOBS, SNAPS = jobs, snaps


def make_snap(j):
    """穴の上で下ろし始める瞬間の状態。小さな配列だけを返し、あとで使い回す。"""
    k, r, est = JOBS[j]
    cfg = config_from_row(r)
    s = run_grasp_episode(cfg, est, snapshot=True)
    if not isinstance(s, tuple):
        return None
    m, d, info = s
    q = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.ctrl.copy(), d.time)
    mujoco.mj_forward(m, d)
    off = (d.site_xpos[m.site("peg_tip").id] - d.site_xpos[m.site("tcp").id])[:2]
    return q, info, np.array(cfg.hole_xy) - est["hole_xy"] - off


def snap(j):
    k, r, est = JOBS[j]
    cfg = config_from_row(r)
    if SNAPS[j] is None:
        return cfg, est, None, None
    (qp, qv, ac, ct, tm), info, need = SNAPS[j]
    m = mujoco.MjModel.from_xml_string(build_xml(cfg))
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:], d.time = qp, qv, ac, ct, tm
    return cfg, est, (m, d, info), need


def rollout(a):
    chunk, path, seed = a
    out = []
    net = TouchNet(path) if path else None
    for j in chunk:
        cfg, est, s, need = snap(j)
        if need is None:
            continue
        pol = TouchPolicy(net, seed=seed * 10000 + j, **CTL) if net else None
        O, n = [], [0]

        def rec(o):
            if n[0] % EVERY == 0 and len(O) < KEEP:
                O.append([*o["f"], *o["tq"], *o["dxy"], o["t"]])
            n[0] += 1
            return pol(o) if pol else np.zeros(2)
        t0 = s[2]["t"]
        r = run_grasp_episode(cfg, est, release=False, resume=s, policy=rec, residual=True, time_limit=t0 + LIMIT, **SPIRAL)
        X = np.full((KEEP, 9), np.nan)
        if O:
            X[:len(O)] = O
        out.append((JOBS[j][0], need, X, r.success, r.time - t0))
    return out


def main():
    jobs = [(k, *q) for seed in range(100, 106) for k, q in enumerate(T.make_pool(seed)) if k >= 144]
    jobs += [(k, *q) for k, q in enumerate(T.make_pool(0)) if k < 96]
    if os.environ.get("SMOKE"):
        jobs = jobs[:40] + jobs[-40:]
    with Pool(os.cpu_count(), initializer=_init, initargs=(jobs,)) as p:
        snaps = p.map(make_snap, range(len(jobs)), chunksize=4)
    print("状態を保存", sum(x is not None for x in snaps), "/", len(jobs), flush=True)
    n_ch = max(1, len(jobs) // 8)
    chunks = [list(range(i, len(jobs), n_ch)) for i in range(n_ch)]
    with Pool(os.cpu_count(), initializer=_init, initargs=(jobs, snaps)) as p:
        def go(path, seed, name):
            t = time.time()
            R = [r for c in p.map(rollout, [(c, path, seed) for c in chunks], chunksize=1) for r in c]
            np.savez(name, k=[r[0] for r in R], need=[r[1] for r in R], X=np.array([r[2] for r in R], np.float32), ok=[r[3] for r in R], t=[r[4] for r in R])
            v = [r for r in R if r[0] < 96]
            print(name, f"学習用: 成功 {np.mean([r[3] for r in R if r[0] >= 144]):.3f} 平均 {np.mean([r[4] for r in R if r[0] >= 144]):.2f} s ｜ 選ぶ用: 成功 {np.mean([r[3] for r in v]):.3f} 平均 {np.mean([r[4] for r in v]):.2f} s（{time.time() - t:.0f} 秒）", flush=True)
        go(None, 0, "data/touch_r0.npz")
        for nm, noft in (("touch", False), ("touch_noft", True)):
            files = ["data/touch_r0.npz"]
            for r in range(1, 4):
                np.savez(f"models/{nm}_r{r}.npz", **train(files, noft, seed=r, epochs=25))
                files.append(f"data/{nm}_r{r}.npz")
                go(f"models/{nm}_r{r}.npz", r, files[-1])


if __name__ == "__main__":
    main()
