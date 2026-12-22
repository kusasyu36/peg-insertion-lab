"""つかんで差し込む場面の、真上のカメラ画像と正解（穴・棒の位置、棒の向き）の組を作る。

画面の描画が要るので、手元の Mac で実行する:
    PYTHONPATH=. .venv/bin/python scripts/grasp_render.py
出力: data/g_train.npz, g_val.npz, g_test.npz, g_test_shift.npz
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.grasp import PARK_Q  # noqa: E402
from peglab.scene_grasp import build_xml, random_config  # noqa: E402
from peglab.vision_grasp import IMG  # noqa: E402


def cfg_row(cfg):
    return [*cfg.hole_xy, *cfg.peg_xy, cfg.peg_yaw, *cfg.block_rgba[:3], *cfg.table_rgba[:3], *cfg.peg_rgba[:3],
            *cfg.light_dir, *cfg.cam_offset, cfg.cam_tilt]


def render_split(n, seed, shift=False):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, IMG, IMG, 3), np.uint8)
    rows = []
    for i in range(n):
        cfg = random_config(rng)
        if shift:
            cfg.cam_offset = (float(rng.uniform(-0.003, 0.003)), float(rng.uniform(-0.003, 0.003)), 0.0)
            cfg.cam_tilt = float(np.radians(rng.uniform(-0.4, 0.4)))
        m = mujoco.MjModel.from_xml_string(build_xml(cfg))
        d = mujoco.MjData(m)
        for j in range(1, 7):
            d.qpos[m.joint(f"j{j}").qposadr[0]] = PARK_Q[j - 1]
        mujoco.mj_forward(m, d)
        with mujoco.Renderer(m, IMG, IMG) as r:
            r.update_scene(d, camera="overhead")
            imgs[i] = r.render()
        rows.append(cfg_row(cfg))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n}", flush=True)
    return imgs, np.array(rows, np.float32)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    splits = [("g_train", 6000, 11, False), ("g_val", 500, 12, False), ("g_test", 200, 13, False),
              ("g_test_shift", 200, 14, True), ("g_dev", 100, 15, True)]
    only = os.environ.get("ONLY")
    for name, n, seed, shift in splits:
        if only and name != only:
            continue
        print(name, n, flush=True)
        imgs, cfgs = render_split(n, seed, shift)
        np.savez_compressed(f"data/{name}.npz", imgs=imgs, cfgs=cfgs)
    print("done")
