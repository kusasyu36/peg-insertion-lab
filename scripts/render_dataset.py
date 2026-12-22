"""真上のカメラ画像と、穴の本当の位置の組を作る（AI の学習用）。

画面の描画が要るので、手元の Mac で実行する:
    PYTHONPATH=. .venv/bin/python scripts/render_dataset.py
出力: data/train.npz, data/val.npz, data/test.npz
test は評価の試行にそのまま使う（穴の位置・色・照明を保存する）。
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.control import PARK_Q          # noqa: E402
from peglab.scene import build_xml, random_config  # noqa: E402

IMG = 128


def render_split(n, seed, shift=False):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, IMG, IMG, 3), np.uint8)
    xy = np.zeros((n, 2), np.float32)
    cfgs = []
    for i in range(n):
        cfg = random_config(rng)
        if shift:   # カメラの取り付けが少しずれた場合（学習には使わない）
            cfg.cam_offset = (float(rng.uniform(-0.003, 0.003)), float(rng.uniform(-0.003, 0.003)), 0.0)
            cfg.cam_tilt = float(np.radians(rng.uniform(-0.4, 0.4)))
        m = mujoco.MjModel.from_xml_string(build_xml(cfg))
        d = mujoco.MjData(m)
        d.qpos[:6] = PARK_Q
        mujoco.mj_forward(m, d)
        with mujoco.Renderer(m, IMG, IMG) as r:
            r.update_scene(d, camera="overhead")
            imgs[i] = r.render()
        xy[i] = cfg.hole_xy
        cfgs.append([*cfg.hole_xy, *cfg.block_rgba[:3], *cfg.table_rgba[:3], *cfg.light_dir, *cfg.cam_offset, cfg.cam_tilt])
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{n}", flush=True)
    return imgs, xy, np.array(cfgs, np.float32)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    splits = [("train", 3000, 1, False), ("val", 400, 2, False), ("test", 200, 3, False), ("test_shift", 200, 4, True)]
    only = os.environ.get("ONLY")
    for name, n, seed, shift in splits:
        if only and name != only:
            continue
        print(name, n, flush=True)
        imgs, xy, cfgs = render_split(n, seed, shift)
        np.savez_compressed(f"data/{name}.npz", imgs=imgs, xy=xy, cfgs=cfgs)
    print("done")
