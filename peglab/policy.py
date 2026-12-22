"""穴を探す動きの方策（小さなニューラルネット、NumPy だけで動く）。

入力: 手首の力覚センサーの力 3・トルク 3（当たる前を 0 点にした値）、推定した穴の位置から TCP がどれだけ動いたか 2、
      経過時間と、周期の違う 2 組の sin・cos（ぐるぐる回る動きを作りやすくするため）。
出力: 横方向の速度 (vx, vy)。最大 4 cm/s。
本当の穴の位置は入力に入れない（実機では分からないため）。
"""
import numpy as np

V_MAX = 0.04
SIZES = (13, 32, 32, 2)


def n_params(sizes=SIZES):
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def features(o):
    t = o["t"]
    f, tq = o["f"], o["tq"]
    return np.concatenate([f / 20.0, tq / 0.5, o["dxy"] / 0.01, [t / 10.0],
                           [np.sin(2 * np.pi * t / 1.0), np.cos(2 * np.pi * t / 1.0)],
                           [np.sin(2 * np.pi * t / 0.4), np.cos(2 * np.pi * t / 0.4)]]).clip(-5, 5)


class MLPPolicy:
    def __init__(self, theta, sizes=SIZES):
        self.W, i = [], 0
        for a, b in zip(sizes[:-1], sizes[1:]):
            W = theta[i:i + a * b].reshape(a, b)
            i += a * b
            bb = theta[i:i + b]
            i += b
            self.W.append((W, bb))

    def __call__(self, o):
        x = features(o)
        for k, (W, b) in enumerate(self.W):
            x = x @ W + b
            x = np.tanh(x)
        return x * V_MAX


def init_theta(rng, sizes=SIZES):
    parts = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        parts += [rng.normal(0, 1 / np.sqrt(a), a * b), np.zeros(b)]
    return np.concatenate(parts)


def load_policy(path):
    return MLPPolicy(np.load(path)["theta"])
