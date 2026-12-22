"""棒を「つかんで、向きを合わせて、差し込む」場面。

手先に平行グリッパー（2本指）と力覚センサーを付け、机の上に立てた棒（自由に動く物体）をつかむ。
棒の位置と向き（鉛直軸まわりの回転）、穴の位置は試行ごとに変わり、真上のカメラで見て推定する。
"""
from dataclasses import dataclass, field

import numpy as np

from peglab.scene import HOLE_DEPTH, PEG_HALF, PEG_LEN, TABLE_Z, _lookat

NOMINAL_HOLE = np.array([0.55, -0.04])   # 穴の「だいたいの」位置
NOMINAL_PEG = np.array([0.55, 0.10])     # 棒を置く場所の「だいたいの」位置
FINGER_LEN = 0.045       # 指の長さ（手のひらから指先まで）[m]
TCP_DOWN = 0.040         # 手首の取り付け面から TCP（指の間の、指先から 5 mm 上）までの距離 [m]
CAM_H = 0.60             # 真上のカメラの高さ [m]
CAM_FOVY = 30.0
FINGER_IN = 0.008      # 指の内側の面の位置（関節 0 のとき、中心から）[m]。棒の半幅 10 mm より内側なので、閉じると棒を挟む
GRIP_OPEN = 0.025      # 開いたときの指の関節の値
GRIP_CLOSE = -0.012    # 閉じる指令（棒に当たって止まり、指1本あたり約 40 N で挟む）
CAM_CENTER = np.array([0.55, 0.03])


@dataclass
class GraspConfig:
    hole_xy: tuple = (0.55, -0.04)
    peg_xy: tuple = (0.55, 0.10)
    peg_yaw: float = 0.0                  # 棒の向き [rad]（四角なので 90° ごとに同じ形）
    clearance: float = 0.0005             # 片側のすき間 [m]
    block_rgba: tuple = (0.25, 0.45, 0.85, 1.0)
    table_rgba: tuple = (0.75, 0.72, 0.68, 1.0)
    peg_rgba: tuple = (0.95, 0.55, 0.15, 1.0)
    light_dir: tuple = (0.0, 0.0, -1.0)
    friction: float = 0.4                 # 棒と穴・机の摩擦
    finger_friction: float = 1.2          # 指の滑り止め
    peg_mass: float = 0.15
    cam_offset: tuple = (0.0, 0.0, 0.0)
    cam_tilt: float = 0.0
    extra: dict = field(default_factory=dict)


def _hole_block(cfg: GraspConfig) -> str:
    hx, hy = cfg.hole_xy
    w = PEG_HALF + cfg.clearance
    t = 0.03
    h = HOLE_DEPTH / 2
    rgba = " ".join(f"{c:.3f}" for c in cfg.block_rgba)
    walls = [(w + t / 2, 0.0, t / 2, w + t), (-(w + t / 2), 0.0, t / 2, w + t),
             (0.0, w + t / 2, w, t / 2), (0.0, -(w + t / 2), w, t / 2)]
    geoms = "\n".join(
        f'<geom name="wall{i}" type="box" pos="{px:.4f} {py:.4f} 0" size="{sx:.4f} {sy:.4f} {h:.4f}" '
        f'rgba="{rgba}" friction="{cfg.friction} 0.005 0.0001"/>' for i, (px, py, sx, sy) in enumerate(walls))
    return f"""
    <body name="hole_block" pos="{hx:.4f} {hy:.4f} {TABLE_Z + h:.4f}">
      {geoms}
      <site name="hole_top" pos="0 0 {h:.4f}" size="0.003" rgba="1 0 0 0"/>
    </body>"""


def build_xml(cfg: GraspConfig | None = None) -> str:
    cfg = cfg or GraspConfig()
    table = " ".join(f"{c:.3f}" for c in cfg.table_rgba)
    pegc = " ".join(f"{c:.3f}" for c in cfg.peg_rgba)
    ld = " ".join(f"{c:.3f}" for c in cfg.light_dir)
    px, py = cfg.peg_xy
    qw, qz = np.cos(cfg.peg_yaw / 2), np.sin(cfg.peg_yaw / 2)
    ff = cfg.finger_friction
    cx, cy = CAM_CENTER + np.array(cfg.cam_offset[:2])
    return f"""
<mujoco model="grasp_and_insert">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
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
    <default class="finger">
      <joint type="slide" axis="0 1 0" damping="20" armature="0.01" range="-0.012 0.03"/>
      <geom type="box" rgba="0.25 0.25 0.28 1" friction="{ff} 0.01 0.001" condim="6" mass="0.05"/>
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
    <geom name="table" type="box" pos="0.45 0 -0.02" size="0.45 0.45 0.02" rgba="{table}" friction="{cfg.friction} 0.005 0.0001"/>
    <camera name="overhead" pos="{cx:.4f} {cy:.4f} {CAM_H + cfg.cam_offset[2]:.4f}" xyaxes="0 -1 0 {np.cos(cfg.cam_tilt):.5f} 0 {np.sin(cfg.cam_tilt):.5f}" fovy="{CAM_FOVY}"/>
    <camera name="side" {_lookat((1.15, -0.95, 0.65), (0.36, 0.05, 0.12))} fovy="42"/>
    <camera name="close" {_lookat((0.80, -0.30, 0.20), (0.55, 0.02, 0.06))} fovy="38"/>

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
                  <site name="ft" pos="0 0 0" size="0.005" rgba="0 0 0 0"/>
                  <geom type="cylinder" size="0.03 0.008" pos="0 0 -0.008" rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0" mass="0"/>
                  <body name="palm" pos="0 0 -0.016">
                    <inertial pos="0 0 -0.006" mass="0.2" diaginertia="0.0002 0.0002 0.0002"/>
                    <geom name="palm" type="box" pos="0 0 -0.006" size="0.018 0.05 0.006" rgba="0.3 0.3 0.33 1" contype="0" conaffinity="0"/>
                    <site name="tcp" pos="0 0 {-(TCP_DOWN - 0.016):.4f}" size="0.004" rgba="0 1 0 0"/>
                    <body name="finger_l" pos="0 0 -0.012">
                      <joint name="fl" class="finger"/>
                      <geom name="fl" class="finger" pos="0 {FINGER_IN + 0.004:.4f} {-FINGER_LEN / 2:.4f}" size="0.012 0.004 {FINGER_LEN / 2:.4f}"/>
                    </body>
                    <body name="finger_r" pos="0 0 -0.012">
                      <joint name="fr" class="finger" axis="0 -1 0"/>
                      <geom name="fr" class="finger" pos="0 {-(FINGER_IN + 0.004):.4f} {-FINGER_LEN / 2:.4f}" size="0.012 0.004 {FINGER_LEN / 2:.4f}"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="peg" pos="{px:.4f} {py:.4f} {TABLE_Z + PEG_LEN / 2 + 0.0005:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}">
      <freejoint name="peg_free"/>
      <inertial pos="0 0 0" mass="{cfg.peg_mass}" diaginertia="0.00013 0.00013 0.00001"/>
      <geom name="peg" type="box" size="{PEG_HALF} {PEG_HALF} {PEG_LEN / 2:.4f}" rgba="{pegc}" friction="{cfg.friction} 0.005 0.0001" condim="4"/>
      <site name="peg_tip" pos="0 0 {-PEG_LEN / 2:.4f}" size="0.004" rgba="1 1 0 0"/>
      <site name="peg_top" pos="0 0 {PEG_LEN / 2:.4f}" size="0.004" rgba="1 1 0 0"/>
    </body>
    {_hole_block(cfg)}
  </worldbody>
  <equality>
    <!-- 2 本の指は連動して、同じだけ開閉する（ふつうの平行グリッパーと同じ） -->
    <joint joint1="fl" joint2="fr" polycoef="0 1 0 0 0" solref="0.002 1"/>
  </equality>
  <contact>
    <exclude body1="palm" body2="finger_l"/>
    <exclude body1="palm" body2="finger_r"/>
  </contact>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-150 150"/>
    <motor name="m2" joint="j2" ctrlrange="-150 150"/>
    <motor name="m3" joint="j3" ctrlrange="-150 150"/>
    <motor name="m4" joint="j4" ctrlrange="-40 40"/>
    <motor name="m5" joint="j5" ctrlrange="-40 40"/>
    <motor name="m6" joint="j6" ctrlrange="-40 40"/>
    <position name="gl" joint="fl" kp="2000" ctrlrange="-0.012 0.03" forcerange="-60 60"/>
    <position name="gr" joint="fr" kp="2000" ctrlrange="-0.012 0.03" forcerange="-60 60"/>
  </actuator>
  <sensor>
    <force name="ft_force" site="ft"/>
    <torque name="ft_torque" site="ft"/>
  </sensor>
</mujoco>
"""


def random_config(rng: np.random.Generator, spread: float = 0.03, peg_spread: float = 0.02,
                  yaw_range: float = np.radians(40), randomize_look: bool = True) -> GraspConfig:
    cfg = GraspConfig(hole_xy=tuple(NOMINAL_HOLE + rng.uniform(-spread, spread, 2)),
                      peg_xy=tuple(NOMINAL_PEG + rng.uniform(-peg_spread, peg_spread, 2)),
                      peg_yaw=float(rng.uniform(-yaw_range, yaw_range)))
    if randomize_look:
        cfg.block_rgba = tuple(np.clip(np.array([0.25, 0.45, 0.85]) + rng.uniform(-0.15, 0.15, 3), 0, 1)) + (1.0,)
        cfg.table_rgba = tuple(np.clip(np.array([0.75, 0.72, 0.68]) + rng.uniform(-0.1, 0.1, 3), 0, 1)) + (1.0,)
        cfg.peg_rgba = tuple(np.clip(np.array([0.95, 0.55, 0.15]) + rng.uniform(-0.1, 0.1, 3), 0, 1)) + (1.0,)
        d = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), -1.0])
        cfg.light_dir = tuple(d / np.linalg.norm(d))
    return cfg


def config_from_row(r) -> GraspConfig:
    """データセットに保存した 1 行から設定を戻す（列の並びは scripts/grasp_render.py の cfg_row）。"""
    r = [float(v) for v in r]
    return GraspConfig(hole_xy=(r[0], r[1]), peg_xy=(r[2], r[3]), peg_yaw=r[4],
                       block_rgba=(*r[5:8], 1.0), table_rgba=(*r[8:11], 1.0), peg_rgba=(*r[11:14], 1.0),
                       light_dir=tuple(r[14:17]), cam_offset=tuple(r[17:20]), cam_tilt=r[20])
