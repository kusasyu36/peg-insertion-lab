"""穴に棒を差し込む作業の MuJoCo シーンを作る。

アームは6自由度の自作モデル（カプセルと箱の組み合わせ）。
先端に四角い棒（peg）を固定し、机の上の穴あきブロックに差し込む。
"""
from dataclasses import dataclass

import numpy as np

PEG_HALF = 0.010      # 棒の断面の半幅 [m]（2 cm 角）
PEG_LEN = 0.10        # 棒の長さ [m]
HOLE_DEPTH = 0.040    # 穴の深さ [m]
TABLE_Z = 0.0         # 机の面の高さ
NOMINAL_HOLE = np.array([0.55, 0.0])  # 穴の「だいたいの」位置（カタログ上の位置）


@dataclass
class SceneConfig:
    hole_xy: tuple = (0.55, 0.0)
    clearance: float = 0.0005          # 片側のすき間 [m]（0.5 mm）
    block_rgba: tuple = (0.25, 0.45, 0.85, 1.0)
    table_rgba: tuple = (0.75, 0.72, 0.68, 1.0)
    light_dir: tuple = (0.0, 0.0, -1.0)
    friction: float = 0.4
    cam_offset: tuple = (0.0, 0.0, 0.0)   # カメラの取り付けのずれ [m]（試験用）
    cam_tilt: float = 0.0                 # カメラの傾き [rad]（x 軸まわり、試験用）


def _lookat(pos, target):
    """カメラを pos から target に向ける xyaxes を作る（z 軸が上になるように）。"""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = target - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    p = " ".join(f"{v:.4f}" for v in pos)
    a = " ".join(f"{v:.4f}" for v in (*x, *y))
    return f'pos="{p}" xyaxes="{a}"'


def _hole_block(cfg: SceneConfig) -> str:
    """穴の周りを4枚の箱で囲んだブロック。"""
    hx, hy = cfg.hole_xy
    w = PEG_HALF + cfg.clearance          # 穴の半幅
    t = 0.03                              # 壁の厚み
    h = HOLE_DEPTH / 2
    z = TABLE_Z + h
    rgba = " ".join(f"{c:.3f}" for c in cfg.block_rgba)
    walls = [
        (w + t / 2, 0.0, t / 2, w + t),   # +x 側
        (-(w + t / 2), 0.0, t / 2, w + t),
        (0.0, w + t / 2, w, t / 2),       # +y 側
        (0.0, -(w + t / 2), w, t / 2),
    ]
    geoms = "\n".join(
        f'<geom name="wall{i}" type="box" pos="{px:.4f} {py:.4f} 0" size="{sx:.4f} {sy:.4f} {h:.4f}" '
        f'rgba="{rgba}" friction="{cfg.friction} 0.005 0.0001"/>'
        for i, (px, py, sx, sy) in enumerate(walls)
    )
    # 穴の底（深さぶん下がった所に薄い板。机の面と同じ高さ）
    return f"""
    <body name="hole_block" pos="{hx:.4f} {hy:.4f} {z:.4f}">
      {geoms}
      <site name="hole_top" pos="0 0 {h:.4f}" size="0.003" rgba="1 0 0 0"/>
    </body>"""


def build_xml(cfg: SceneConfig | None = None) -> str:
    cfg = cfg or SceneConfig()
    table = " ".join(f"{c:.3f}" for c in cfg.table_rgba)
    ld = " ".join(f"{c:.3f}" for c in cfg.light_dir)
    return f"""
<mujoco model="peg_in_hole">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
  </visual>
  <default>
    <joint damping="2.0" armature="0.05"/>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <default class="link">
      <geom type="capsule" rgba="0.82 0.82 0.85 1" contype="0" conaffinity="0" mass="0"/>
    </default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.22 0.25" rgb2="0.15 0.16 0.18" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.3 -0.4 1.6" dir="{ld}" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light name="fill" pos="-0.5 0.5 1.2" dir="0.3 -0.3 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 -0.4" size="2 2 0.1" material="floor" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0.45 0 -0.02" size="0.45 0.45 0.02" rgba="{table}"
          friction="{cfg.friction} 0.005 0.0001"/>
    <camera name="overhead" pos="{0.55 + cfg.cam_offset[0]:.4f} {cfg.cam_offset[1]:.4f} {0.50 + cfg.cam_offset[2]:.4f}" xyaxes="0 -1 0 {np.cos(cfg.cam_tilt):.5f} 0 {np.sin(cfg.cam_tilt):.5f}" fovy="30"/>
    <camera name="side" {_lookat((1.15, -0.95, 0.65), (0.32, 0.05, 0.12))} fovy="42"/>
    <camera name="close" {_lookat((0.74, -0.22, 0.14), (0.56, 0.0, 0.05))} fovy="32"/>

    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.07 0.03" pos="0 0 0.03" rgba="0.3 0.3 0.33 1" contype="0" conaffinity="0" mass="0"/>
      <body name="link1" pos="0 0 0.06">
        <joint name="j1" axis="0 0 1" range="-3.1 3.1"/>
        <inertial pos="0 0 0.08" mass="3.0" diaginertia="0.02 0.02 0.01"/>
        <geom class="link" fromto="0 0 0 0 0 0.16" size="0.055"/>
        <body name="link2" pos="0 0 0.16">
          <joint name="j2" axis="0 1 0" range="-3.1 3.1"/>
          <inertial pos="0.18 0 0" mass="3.0" diaginertia="0.01 0.05 0.05"/>
          <geom class="link" fromto="0 0 0 0.36 0 0" size="0.045"/>
          <body name="link3" pos="0.36 0 0">
            <joint name="j3" axis="0 1 0" range="-3.1 3.1"/>
            <inertial pos="0.15 0 0" mass="2.0" diaginertia="0.005 0.03 0.03"/>
            <geom class="link" fromto="0 0 0 0.32 0 0" size="0.038"/>
            <body name="link4" pos="0.32 0 0">
              <joint name="j4" axis="0 1 0" range="-3.1 3.1"/>
              <inertial pos="0 0 -0.04" mass="0.8" diaginertia="0.002 0.002 0.001"/>
              <geom class="link" fromto="0 0 0 0 0 -0.08" size="0.032"/>
              <body name="link5" pos="0 0 -0.08">
                <joint name="j5" axis="0 0 1" range="-3.1 3.1"/>
                <inertial pos="0 0 -0.03" mass="0.6" diaginertia="0.001 0.001 0.001"/>
                <geom class="link" fromto="0 0 0 0 0 -0.06" size="0.03" rgba="0.35 0.35 0.4 1"/>
                <body name="link6" pos="0 0 -0.06">
                  <joint name="j6" axis="1 0 0" range="-3.1 3.1"/>
                  <inertial pos="0 0 -0.03" mass="0.4" diaginertia="0.001 0.001 0.0005"/>
                  <geom type="cylinder" size="0.03 0.012" pos="0 0 -0.012" rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0" mass="0"/>
                  <body name="peg" pos="0 0 -0.024">
                    <inertial pos="0 0 {-PEG_LEN/2:.4f}" mass="0.15" diaginertia="0.0002 0.0002 0.00002"/>
                    <geom name="peg" type="box" pos="0 0 {-PEG_LEN/2:.4f}" size="{PEG_HALF} {PEG_HALF} {PEG_LEN/2:.4f}"
                          rgba="0.95 0.55 0.15 1" friction="{cfg.friction} 0.005 0.0001"/>
                    <site name="peg_tip" pos="0 0 {-PEG_LEN:.4f}" size="0.004" rgba="1 1 0 0"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    {_hole_block(cfg)}
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-150 150"/>
    <motor name="m2" joint="j2" ctrlrange="-150 150"/>
    <motor name="m3" joint="j3" ctrlrange="-150 150"/>
    <motor name="m4" joint="j4" ctrlrange="-40 40"/>
    <motor name="m5" joint="j5" ctrlrange="-40 40"/>
    <motor name="m6" joint="j6" ctrlrange="-40 40"/>
  </actuator>
  <sensor>
    <force name="peg_force" site="peg_tip"/>
  </sensor>
</mujoco>
"""


def random_config(rng: np.random.Generator, spread: float = 0.03, randomize_look: bool = True) -> SceneConfig:
    """穴の位置を「だいたいの位置」から最大 spread [m] ずらす。見た目も少し変える。"""
    off = rng.uniform(-spread, spread, size=2)
    cfg = SceneConfig(hole_xy=tuple(NOMINAL_HOLE + off))
    if randomize_look:
        base = np.array([0.25, 0.45, 0.85])
        cfg.block_rgba = tuple(np.clip(base + rng.uniform(-0.15, 0.15, 3), 0, 1)) + (1.0,)
        cfg.table_rgba = tuple(np.clip(np.array([0.75, 0.72, 0.68]) + rng.uniform(-0.1, 0.1, 3), 0, 1)) + (1.0,)
        d = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), -1.0])
        cfg.light_dir = tuple(d / np.linalg.norm(d))
    return cfg


def config_from_row(r) -> SceneConfig:
    """データセットに保存した 1 行（穴の位置、色、照明、カメラのずれ）から設定を戻す。"""
    cfg = SceneConfig(hole_xy=(float(r[0]), float(r[1])), block_rgba=tuple(map(float, r[2:5])) + (1.0,),
                      table_rgba=tuple(map(float, r[5:8])) + (1.0,), light_dir=tuple(map(float, r[8:11])))
    if len(r) >= 15:
        cfg.cam_offset = tuple(map(float, r[11:14]))
        cfg.cam_tilt = float(r[14])
    return cfg
