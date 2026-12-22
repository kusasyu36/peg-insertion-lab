"""触覚の方策の版（r2, r3）と中心を動かす速さを、g_train の 0〜95（推定のずれは新しい 3 通り）で選ぶ。
力覚あり・なしとも同じ候補から選ぶ。比較のため渦巻きだけの場合も出す。"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.collect_touch as C  # noqa: E402
import scripts.train_rl as T  # noqa: E402
from peglab.grasp import run_grasp_episode  # noqa: E402
from peglab.touch import TouchNet, TouchPolicy  # noqa: E402

CTLS = [(5, .03), (10, .05), (15, .1)]
CONDS = [None] + [(n, r, g, v) for n in ("touch", "touch_noft") for r in (2, 3) for g, v in CTLS]


def one(j):
    out = []
    for c in CONDS:
        cfg, est, s, _ = C.snap(j)
        if s is None:
            out.append((0, 10.0, 0.0)); continue
        pol = TouchPolicy(TouchNet(f"models/{c[0]}_r{c[1]}.npz"), seed=j, gain=c[2], v_max=c[3]) if c else None
        t0 = s[2]["t"]
        r = run_grasp_episode(cfg, est, release=False, resume=s, policy=pol, residual=True, time_limit=t0 + 10, **C.SPIRAL)
        out.append((int(r.success), r.time - t0, r.max_force))
    return out


if __name__ == "__main__":
    jobs = [(k, *q) for sd in (200, 201, 202) for k, q in enumerate(T.make_pool(sd)) if k < 96]
    with Pool(8, initializer=C._init, initargs=(jobs,)) as p:
        snaps = p.map(C.make_snap, range(len(jobs)), chunksize=4)
    with Pool(8, initializer=C._init, initargs=(jobs, snaps)) as p:
        R = np.array(p.map(one, range(len(jobs)), chunksize=2))
    res = []
    for i, c in enumerate(CONDS):
        ok, t = R[:, i, 0], R[:, i, 1]; d = t - R[:, 0, 1]
        res.append(dict(cond=c, success=ok.mean(), time=t.mean(), med=float(np.median(t[ok == 1])), force=float(np.median(R[:, i, 2])), diff=d.mean(), se=d.std() / len(d) ** .5))
        print(c, {k: round(v, 3) for k, v in res[-1].items() if k != "cond"}, flush=True)
    json.dump(res, open("results/touch_tuning.json", "w"), ensure_ascii=False, indent=1)
