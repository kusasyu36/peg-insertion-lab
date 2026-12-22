"""学習した CNN で、試験の画像すべての推定値を出して保存する（評価や強化学習は、この推定値を使う）。
出力: results/g_est_<試験名>.npz"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.vision_grasp import SceneEstimator  # noqa: E402

est = SceneEstimator()
os.makedirs("results", exist_ok=True)
for name in ("g_train", "g_test", "g_test_shift", "g_dev"):
    if not os.path.exists(f"data/{name}.npz"):
        continue
    e = est(np.load(f"data/{name}.npz")["imgs"])
    np.savez(f"results/g_est_{name}.npz", **e)
    print(name, "saved", flush=True)
