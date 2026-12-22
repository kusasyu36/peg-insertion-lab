"""評価の CSV から数字をまとめ、results/summary.json と README の表を作る。
レポートと動画は、この summary.json の数字を使う（手で書き写さない）。
"""
import csv
import json
import os
import re

import numpy as np

NAMES = {
    "A_nominal_stiff": "カタログ位置 ＋ 固い位置制御",
    "B_nominal_impedance": "カタログ位置 ＋ インピーダンス制御",
    "C_vision_stiff": "AI ＋ 固い位置制御",
    "D_vision_impedance": "AI ＋ インピーダンス制御＋探索（提案）",
    "E_true_impedance": "本当の位置 ＋ インピーダンス制御（上限の参考）",
    "F_vision_stiff_search": "AI ＋ 固い位置制御＋探索",
    "G_vision_impedance_nosearch": "AI ＋ インピーダンス制御、探索なし",
}


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def summarize(test):
    rows = list(csv.DictReader(open(f"results/trials_{test}.csv")))
    out = {}
    for cond in NAMES:
        rs = [r for r in rows if r["cond"] == cond]
        if not rs:
            continue
        k = sum(int(r["success"]) for r in rs)
        lo, hi = wilson(k, len(rs))
        ts = [float(r["time"]) for r in rs if r["success"] == "1"]
        fl = lambda key: [float(r[key]) for r in rs]  # noqa: E731
        out[cond] = dict(name=NAMES[cond], k=k, n=len(rs), rate=k / len(rs), lo=lo, hi=hi,
                         time_med=float(np.median(ts)) if ts else None,
                         max_force_med=float(np.median(fl("max_force"))),
                         end_force_med=float(np.median(fl("end_force"))),
                         tilt_med=float(np.median(fl("max_tilt_deg"))),
                         err_med=float(np.median(fl("est_error_mm"))))
    e = np.array([float(r["est_error_mm"]) for r in rows if r["cond"] == "D_vision_impedance"])
    est = dict(mean=float(e.mean()), median=float(np.median(e)), p95=float(np.percentile(e, 95)), max=float(e.max()))
    return out, est


def pct(x):
    return f"{x * 100:.1f} %".replace(".0 %", " %")


def main():
    S = {}
    for test in ("test", "test_shift"):
        if os.path.exists(f"results/trials_{test}.csv"):
            S[test], S[f"{test}_est"] = summarize(test)
    if os.path.exists("results/failure_analysis.json"):
        S["failures"] = json.load(open("results/failure_analysis.json"))
    json.dump(S, open("results/summary.json", "w"), ensure_ascii=False, indent=1)

    # README の表を書き換える
    lines = ["| やり方 | ふつうのカメラ | カメラがずれたとき |", "|---|---|---|"]
    for cond, name in NAMES.items():
        a = S.get("test", {}).get(cond)
        b = S.get("test_shift", {}).get(cond)
        fa = f"{pct(a['rate'])}（最大接触力 {a['max_force_med']:.0f} N）" if a else "−"
        fb = f"{pct(b['rate'])}（最大接触力 {b['max_force_med']:.0f} N）" if b else "−"
        lines.append(f"| {name} | {fa} | {fb} |")
    table = "\n".join(lines)
    readme = open("README.md").read()
    readme = re.sub(r"<!-- RESULTS -->.*?<!-- /RESULTS -->", f"<!-- RESULTS -->\n{table}\n<!-- /RESULTS -->", readme, flags=re.S)
    open("README.md", "w").write(readme)
    print(table)


if __name__ == "__main__":
    main()
