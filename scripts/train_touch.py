"""触覚の推定ネットワーク（peglab/touch.py）を教師あり学習で作る。

    PYTHONPATH=. .venv/bin/python scripts/train_touch.py <データ.npz ...> 
出力: models/touch.npz, models/touch_noft.npz（力覚を隠した比較用）
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.touch import BIAS_FT, features, N_FEAT, NOISE_FT, NOISE_POS, SCALE_MM  # noqa: E402


def load(paths, noft, seed=0):
    F, Y, K, S = [], [], [], []
    rng = np.random.default_rng(1000 + seed)
    for p in paths:
        z = np.load(p)
        for k, need, X in zip(z["k"], z["need"], z["X"]):
            X = X[~np.isnan(X[:, 0])].copy()
            if not len(X):
                continue
            # センサーの雑音: 毎回変わる分と、0 点を取ったときに入る 1 試行ずっと同じ分
            X[:, :6] += rng.normal(0, 1, (len(X), 6)) * NOISE_FT + rng.normal(0, 1, 6) * BIAS_FT
            X[:, 6:8] += rng.normal(0, NOISE_POS, (len(X), 2))
            if noft:
                X[:, :6] = 0
            F.append(features(X)); Y.append(np.repeat(need[None] * SCALE_MM, len(X), 0))
            K.append(np.full(len(X), k)); S.append(np.arange(len(X)))
    return map(np.concatenate, (F, Y, K, S))


def train(paths, noft, seed=0, H=96, epochs=40, bs=512, lr=2e-3, wd=1e-4):
    F, Y, K, S = load(paths, noft, seed)
    tr, va = K >= 144, K < 96
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    Z = np.clip((F - mu) / sd, -5, 5)
    rng = np.random.default_rng(seed)
    sz = [N_FEAT, H, H, 2]
    P = [rng.normal(0, 1 / np.sqrt(sz[i]), (sz[i], sz[i + 1])) for i in range(3)] + [np.zeros(sz[i + 1]) for i in range(3)]
    M, V, t = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P], 0

    def fwd(x):
        a = np.tanh(x @ P[0] + P[3]); b = np.tanh(a @ P[1] + P[4])
        return a, b, b @ P[2] + P[5]
    idx, best = np.flatnonzero(tr), (1e9, None)
    for ep in range(epochs):
        rng.shuffle(idx)
        rate = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        for s in range(0, len(idx) - bs, bs):
            j = idx[s:s + bs]; x = Z[j]; a, b, y = fwd(x)
            e = y - Y[j]; n = np.sqrt((e ** 2).sum(1, keepdims=True) + 0.1)
            g3 = e / n / len(j); g2 = (g3 @ P[2].T) * (1 - b * b); g1 = (g2 @ P[1].T) * (1 - a * a)
            G = [x.T @ g1, a.T @ g2, b.T @ g3, g1.sum(0), g2.sum(0), g3.sum(0)]
            t += 1
            for q in range(6):
                M[q] = .9 * M[q] + .1 * G[q]; V[q] = .999 * V[q] + .001 * G[q] ** 2
                P[q] -= rate * (M[q] / (1 - .9 ** t) / (np.sqrt(V[q] / (1 - .999 ** t)) + 1e-8) + (wd * P[q] if q < 3 else 0))
        err = np.linalg.norm(fwd(Z[va])[2] - Y[va], axis=1).mean()
        if err < best[0]:
            best = (err, [p.copy() for p in P])
    P = best[1]
    e = np.linalg.norm(fwd(Z[va])[2] - Y[va], axis=1); s = S[va]; b = np.linalg.norm(Y[va], axis=1)
    print("noft" if noft else "touch", "seed", seed, "データ", int(tr.sum()), "誤差の中央 mm:", {w: (round(float(np.median(e[s == w])), 2), "元", round(float(np.median(b[s == w])), 2)) for w in (0, 5, 10, 30, 60)}, flush=True)
    return dict(mu=mu, sd=sd, noft=noft, **{f"W{i}": P[i] for i in range(3)}, **{f"b{i}": P[3 + i] for i in range(3)})


if __name__ == "__main__":
    for noft in (False, True):
        np.savez("models/touch_noft.npz" if noft else "models/touch.npz", **train(sys.argv[1:], noft))
