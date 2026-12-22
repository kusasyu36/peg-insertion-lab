"""触れたときの力・トルクと手先の動きの履歴から、穴がどちらに何 mm ずれているかを当てる小さなネットワーク。

学習では、シミュレーターが知っている本当の穴の位置を正解として使う（教師あり学習）。
動かすときに使うのは、手首の力覚センサーと手先の位置だけ。NumPy だけで動く。
"""
import numpy as np

EVERY = 10                      # 何ステップごとに見るか
SCALE_MM = 1000.0
# センサーの雑音（標準偏差）。力とトルクは 1 ステップ（2 ms）ごとに入り、EVERY 回分を平均してから使う。
# 手先の位置は平均しても減らない誤差とみなす。0 点の誤差（BIAS）は 1 回の試行の間ずっと同じ。
RAW_FT = np.array([0.3, 0.3, 0.3, 0.01, 0.01, 0.01])
NOISE_FT = RAW_FT / np.sqrt(EVERY)
BIAS_FT = NOISE_FT
NOISE_POS = 5e-5
ALPHAS = (0.3, 0.07)            # 速い平均と遅い平均（EVERY ごとの更新）
N_FEAT = 8 * (2 + len(ALPHAS)) + 1


def features(X):
    """X: (T, 9) = 力3, トルク3, 手先のずれ2, 時刻 → (T, N_FEAT)。各時刻までの情報だけを使う。"""
    o = X[:, :8]
    out = [o]
    for a in ALPHAS:
        e, s = np.empty_like(o), o[0].copy()
        for i in range(len(o)):
            s = s + a * (o[i] - s)
            e[i] = s
        out.append(e)
    out.append(np.repeat(o[:1], len(o), 0))
    return np.concatenate(out + [X[:, 8:9]], 1)


class TouchNet:
    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd, self.noft = z["mu"], z["sd"], bool(z["noft"])
        self.W = [z[f"W{i}"] for i in range(3)]
        self.b = [z[f"b{i}"] for i in range(3)]

    def __call__(self, F):
        h = np.clip((F - self.mu) / self.sd, -5, 5)
        for i in range(2):
            h = np.tanh(h @ self.W[i] + self.b[i])
        return (h @ self.W[2] + self.b[2]) / SCALE_MM


class TouchPolicy:
    """推定した穴の位置へ、渦巻きの中心を動かす。1 回の試行ごとに作り直す。"""

    def __init__(self, net, seed=0, gain=15.0, v_max=0.05, limit=0.006):
        self.net, self.gain, self.v_max, self.limit = net, gain, v_max, limit
        self.n, self.ema, self.first = 0, None, None
        self.target, self.center = np.zeros(2), np.zeros(2)
        self.rng = np.random.default_rng(seed)
        self.bias = self.rng.normal(0, 1, 6) * BIAS_FT
        self.buf = []

    def __call__(self, o):
        self.buf.append(np.concatenate([o["f"], o["tq"]]) + self.rng.normal(0, 1, 6) * RAW_FT)
        if self.n % EVERY == 0:
            ft = np.mean(self.buf[-EVERY:], 0) + self.bias
            if self.n == 0:                # 探し始めの 1 回目は、触れてから待つ 0.3 秒の平均とみなす
                ft = np.concatenate([o["f"], o["tq"]]) + self.rng.normal(0, 1, 6) * NOISE_FT + self.bias
            if self.net.noft:
                ft = np.zeros(6)
            x = np.concatenate([ft, o["dxy"] + self.rng.normal(0, NOISE_POS, 2)])
            if self.first is None:
                self.first, self.ema = x, [x.copy() for _ in ALPHAS]
            self.ema = [e + a * (x - e) for a, e in zip(ALPHAS, self.ema)]
            self.target = self.net(np.concatenate([x, *self.ema, self.first, [o["t"]]]))
            r = np.linalg.norm(self.target)
            self.target = self.target * min(1.0, self.limit / max(r, 1e-9))
        self.n += 1
        v = self.gain * (self.target - self.center)
        v = v * min(1.0, self.v_max / max(np.linalg.norm(v), 1e-9))
        self.center = self.center + v * o["dt"]
        return v
