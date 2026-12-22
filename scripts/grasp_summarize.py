"""つかんで差し込む評価の集計。docs/evaluation_protocol.md で先に決めた比べ方だけを計算する。

    .venv/bin/python scripts/grasp_summarize.py [g_dev ...]
出力: results/g_summary.json
"""
import csv
import json
import math
import os
import sys

import numpy as np

LIMIT = 30.0
PAIRS = [("touch", "spiral_tuned"), ("touch", "touch_noft"), ("spiral_tuned", "spiral"), ("touch", "stiff")]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(a, b):
    n1, n2 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n1 + n2
    if n == 0:
        return n1, n2, 1.0
    return n1, n2, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n1, n2) + 1)) / 2 ** n)


def main():
    out = {}
    for test in sys.argv[1:] or ["g_test", "g_test_shift"]:
        by = {}
        for r in csv.DictReader(open(f"results/g_trials_{test}.csv")):
            by.setdefault(r["cond"], {})[int(r["trial"])] = r
        S = {}
        for c, rs in by.items():
            v = list(rs.values())
            ok = [r for r in v if r["success"] == "1"]
            k, n = len(ok), len(v)
            lo, hi = wilson(k, n)
            st = {}
            for r in v:
                if r["success"] == "0":
                    st[r["stage"]] = st.get(r["stage"], 0) + 1
            S[c] = dict(n=n, k=k, rate=k / n, lo=lo, hi=hi, grasped=float(np.mean([r["grasped"] == "1" for r in v])),
                        time_med=float(np.median([float(r["time"]) for r in ok])) if ok else None,
                        search_med=float(np.median([float(r["search_time"]) for r in ok])) if ok else None,
                        search_p90=float(np.percentile([float(r["search_time"]) for r in ok], 90)) if ok else None,
                        force_med=float(np.median([float(r["max_force"]) for r in v])), fail_stage=st)
        P = {}
        for a, b in PAIRS:
            if a not in by or b not in by:
                continue
            ids = sorted(set(by[a]) & set(by[b]))
            sa, sb = (np.array([int(by[x][i]["success"]) for i in ids]) for x in (a, b))
            ta, tb = (np.array([float(by[x][i]["time"]) if by[x][i]["success"] == "1" else LIMIT for i in ids]) for x in (a, b))
            d = ta - tb
            boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
            n1, n2, pv = mcnemar(sa, sb)
            P[f"{a}_vs_{b}"] = dict(only_a=n1, only_b=n2, p=pv, dtime=float(d.mean()),
                                    dtime_lo=float(np.percentile(boot, 2.5)), dtime_hi=float(np.percentile(boot, 97.5)))
        first = next(iter(by.values())).values()
        out[test] = dict(conds=S, pairs=P, hole_err_mean=float(np.mean([float(r["hole_err_mm"]) for r in first])),
                         hole_err_max=float(np.max([float(r["hole_err_mm"]) for r in first])),
                         peg_err_mean=float(np.mean([float(r["peg_err_mm"]) for r in first])))
    path = "results/g_summary.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(out)
    json.dump(old, open(path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
