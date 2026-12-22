"""レポート用の図（つかんで差し込む版）。描画は要らない。出力: figures/g*.png

    PYTHONPATH=. .venv/bin/python scripts/grasp_figures.py
"""
import csv, json, os, sys
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.touch import BIAS_FT, NOISE_FT, NOISE_POS, TouchNet, features  # noqa: E402

P = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
font_manager.fontManager.addfont(P)
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=P).get_name(), "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
NAME = {"stiff": "固い位置制御", "spiral": "渦巻き\n（調整前）", "spiral_tuned": "渦巻き\n（調整後）", "touch_noft": "触覚の方策\n（力覚なし）", "touch": "触覚の方策\n（提案）"}
COL = {"stiff": "#9AA0A6", "spiral": "#A8C5E2", "spiral_tuned": "#3B75AF", "touch_noft": "#F3B98A", "touch": "#D9601A"}
S = json.load(open("results/g_summary.json"))


def success():
    f, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    for a, t, ti in zip(ax, ("g_test", "g_test_shift"), ("ふつうのカメラ", "カメラの取り付けがずれた場合")):
        for i, c in enumerate(NAME):
            v = S[t]["conds"][c]
            a.bar(i, v["rate"] * 100, 0.68, color=COL[c])
            a.errorbar(i, v["rate"] * 100, [[(v["rate"] - v["lo"]) * 100], [(v["hi"] - v["rate"]) * 100]], color="#333", capsize=3, lw=1)
            a.text(i, v["hi"] * 100 + 2, f"{v['rate'] * 100:.1f}", ha="center", fontsize=9)
        a.set_xticks(range(5), NAME.values(), fontsize=8); a.set_title(ti, fontsize=10.5); a.set_ylim(0, 112)
    ax[0].set_ylabel("成功率 [%]（各 200 回）")
    f.tight_layout(); f.savefig("figures/g1_success.png", dpi=200); plt.close(f)


def search_time():
    by = {}
    for r in csv.DictReader(open("results/g_trials_g_test_shift.csv")):
        by.setdefault(r["cond"], []).append(float(r["search_time"]) if r["success"] == "1" else np.inf)
    f, a = plt.subplots(figsize=(7.6, 3.4))
    for c in ("touch", "touch_noft", "spiral_tuned", "spiral"):
        t = np.sort(by[c]); x = np.linspace(0, 8, 400)
        a.plot(x, [np.mean(t <= q) * 100 for q in x], color=COL[c], lw=2.2, label=NAME[c].replace("\n", ""))
    a.set_xlabel("穴の縁に触れてからの時間 [秒]"); a.set_ylabel("差し込みが終わった割合 [%]"); a.set_ylim(0, 103); a.set_xlim(0, 8)
    a.grid(alpha=.25); a.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .52))
    f.tight_layout(); f.savefig("figures/g2_time.png", dpi=200); plt.close(f)


def estimate():
    z = np.load("data/touch_r0.npz"); v = np.flatnonzero(z["k"] < 96)
    f, a = plt.subplots(figsize=(7.6, 3.2)); out = {}
    for name in ("touch_noft", "touch"):
        net, rng = TouchNet(f"models/{name}.npz"), np.random.default_rng(7)
        E = np.full((len(v), 50), np.nan); B = E.copy()
        for q, i in enumerate(v):
            X = z["X"][i].astype(float); X = X[~np.isnan(X[:, 0])][:50]
            if not len(X):
                continue
            X[:, :6] += rng.normal(0, 1, (len(X), 6)) * NOISE_FT + rng.normal(0, 1, 6) * BIAS_FT
            X[:, 6:8] += rng.normal(0, NOISE_POS, (len(X), 2))
            if net.noft:
                X[:, :6] = 0
            E[q, :len(X)] = np.linalg.norm(net(features(X)) - z["need"][i], axis=1) * 1000
            B[q, :len(X)] = np.linalg.norm(z["need"][i]) * 1000
        t = np.arange(50) * .02
        a.plot(t, np.nanmedian(E, 0), color=COL[name], lw=2.2, label=NAME[name].replace("\n", ""))
        out[name] = [float(np.nanmedian(E[:, j])) for j in (0, 10, 49)]
    a.plot(t, np.nanmedian(B, 0), color="#777", lw=1.6, ls="--", label="カメラの推定のまま"); out["camera"] = float(np.nanmedian(B[:, 0]))
    a.set_ylim(0); a.set_xlabel("探し始めてからの時間 [秒]"); a.set_ylabel("穴の位置のずれ 中央値 [mm]"); a.grid(alpha=.25); a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.2))
    f.tight_layout(); f.savefig("figures/g3_estimate.png", dpi=200); plt.close(f)
    json.dump(out, open("results/g_estimate.json", "w"), indent=1); print(out)


def paths():
    import scripts.grasp_video as V
    e, c = np.load("results/g_est_g_test_shift.npz")["hole_xy"], np.load("data/g_test_shift.npz")["cfgs"][:, :2]
    err = np.linalg.norm(e - c, axis=1); i = int(np.argsort(np.abs(err - np.median(err)))[1])
    cfg, est = V.trial("g_test_shift", i); f, ax = plt.subplots(1, 3, figsize=(9.4, 3.9), sharey=True)
    for a, n in zip(ax, ("spiral", "spiral_tuned", "touch")):
        pts = []
        r = V.run(cfg, est, n, lambda m, d, info: pts.append(d.site("peg_tip").xpos[:2].copy()) if info["phase"] in ("search", "insert") else None, release=False, every=5)
        q = (np.array(pts) - np.array(cfg.hole_xy)) * 1000
        a.plot(-q[:, 1], q[:, 0], color=COL[n], lw=1.3); a.plot(0, 0, "+", color="k", ms=13, mew=2)
        g = (est["hole_xy"] - np.array(cfg.hole_xy)) * 1000; a.plot(-g[1], g[0], "x", color="#2A9D4A", ms=9, mew=2)
        a.set_title(f"{NAME[n].replace(chr(10), '')}　{'入るまで' if r.success else '失敗'} {len(pts) * .01:.1f} 秒", fontsize=10); a.set_aspect("equal"); a.set_xlim(-8, 8); a.set_ylim(-8, 8); a.set_xlabel("[mm]")
    f.tight_layout(); f.savefig("figures/g4_paths.png", dpi=200, bbox_inches="tight"); plt.close(f)


def vision():
    from PIL import Image
    z = np.load("data/g_test_shift.npz"); f, ax = plt.subplots(1, 4, figsize=(9.4, 2.5))
    for a, i in zip(ax, range(4)):
        a.imshow(Image.fromarray(z["imgs"][i])); a.axis("off")
    f.tight_layout(); f.savefig("figures/g5_camera.png", dpi=170); plt.close(f)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    for fn in (success, search_time, estimate, paths, vision):
        fn()
