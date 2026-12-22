"""つかんで差し込む 1 回分の動き（移動 → つかむ → 持ち上げる → 向きを合わせて運ぶ → 下ろす → 探す → 押し込む → 離す）。

制御は control.py と同じタスク空間のインピーダンス制御。ただし制御する点は指の間の TCP で、
腕の 6 関節だけを動かす（グリッパーの指と棒は別の自由度）。
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from peglab.scene import HOLE_DEPTH, PEG_HALF, PEG_LEN, TABLE_Z
from peglab.scene_grasp import GRIP_CLOSE, GRIP_OPEN, GraspConfig, build_xml

HOLE_TOP = TABLE_Z + HOLE_DEPTH
SUCCESS_DEPTH = 0.030
GRASP_DEPTH = 0.025            # 棒の上端から何 m 下をつかむか（指先は TCP の 5 mm 下）
TRAVEL_Z = 0.20                # 運ぶときの TCP の高さ
PARK_Q = np.array([1.3, -0.62, 1.15, -0.53, 0.0, 0.0])


def yaw_matrix(yaw):
    """真下を向いた手先を、鉛直軸まわりに yaw だけ回した姿勢。"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])   # 関節がすべて 0 の向き＝手先が真下


class ArmImpedance:
    """腕の 6 関節だけを使うタスク空間のインピーダンス制御。"""

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.site = m.site("tcp").id
        self.arm = np.array([m.joint(f"j{i}").dofadr[0] for i in range(1, 7)])
        self.qadr = np.array([m.joint(f"j{i}").qposadr[0] for i in range(1, 7)])
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.M = np.zeros((m.nv, m.nv))
        self.R_des = yaw_matrix(0.0)
        self.q_null = PARK_Q.copy()
        self.peg_geom = m.geom("peg").id
        self.finger_geoms = {m.geom("fl").id, m.geom("fr").id}
        self.ft_force = m.sensor("ft_force").adr[0]
        self.ft_torque = m.sensor("ft_torque").adr[0]

    def tcp(self, d):
        return d.site_xpos[self.site].copy()

    def torque(self, d, x_des, kp_pos, kp_rot=300.0, f_ff=None):
        mujoco.mj_jacSite(self.m, d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp, self.jacr])[:, self.arm]
        mujoco.mj_fullM(self.m, d, self.M)
        M = self.M[np.ix_(self.arm, self.arm)]
        Minv = np.linalg.inv(M)
        Lam = np.linalg.inv(J @ Minv @ J.T + 1e-4 * np.eye(6))
        x = d.site_xpos[self.site]
        R = d.site_xmat[self.site].reshape(3, 3)
        e = np.concatenate([x_des - x, 0.5 * sum(np.cross(R[:, i], self.R_des[:, i]) for i in range(3))])
        v = J @ d.qvel[self.arm]
        kp = np.concatenate([np.asarray(kp_pos, float), np.full(3, kp_rot)])
        F = Lam @ (kp * e - 2.0 * np.sqrt(kp) * v)
        if f_ff is not None:
            F[:3] += f_ff
        tau = J.T @ F + d.qfrc_bias[self.arm]
        Jbar = Minv @ J.T @ Lam
        N = np.eye(6) - J.T @ Jbar.T
        tau += N @ (20.0 * (self.q_null - d.qpos[self.qadr]) - 4.0 * d.qvel[self.arm])
        return tau

    def env_force(self, d) -> np.ndarray:
        """棒が穴や机から受けている力（指からの力は除く）。評価用。"""
        total, f6 = np.zeros(3), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self.peg_geom not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.peg_geom else c.geom1
            if other in self.finger_geoms:
                continue
            mujoco.mj_contactForce(self.m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            total += fw if c.geom2 == self.peg_geom else -fw
        return total

    def wrist_ft(self, d):
        """手首の力覚センサーの値（センサー座標）。"""
        return d.sensordata[self.ft_force:self.ft_force + 3].copy(), d.sensordata[self.ft_torque:self.ft_torque + 3].copy()


@dataclass
class GraspResult:
    success: bool
    grasped: bool
    time: float
    max_force: float
    end_force: float
    in_hand_offset_mm: float      # つかんだあと、棒の中心が指の中心からずれた量（横）
    in_hand_tilt_deg: float       # つかんだあとの棒の傾き
    final_depth: float
    stage: str
    final_lateral_mm: float = 0.0  # 最後に、棒の先が穴の中心から横にどれだけ離れていたか（学習の採点用）
    log: dict = field(default_factory=dict)


def run_grasp_episode(cfg: GraspConfig, est: dict, mode: str = "compliant", time_limit: float = 30.0,
                      spiral_pitch: float = 0.0015, spiral_speed: float = 0.02, record_every: int = 0,
                      renderer_cb=None, policy=None, release: bool = True,
                      insert_kp_rot: float = 300.0, insert_kp_lat: float = 1200.0,
                      snapshot: bool = False, resume=None,
                      residual: bool = False, center_limit: float = 0.006) -> GraspResult:
    """est: {'peg_xy', 'peg_yaw', 'hole_xy'} の推定値。mode: 'stiff' | 'compliant'。
    policy: 探索の代わりに使う方策（obs → 横方向の速度 [m/s]）。None なら渦巻き探索。
    residual=True: 渦巻き探索はそのまま続け、policy の出力で渦巻きの中心だけを動かす（動かせるのは center_limit まで）。
    snapshot=True: 穴の上で下ろし始める瞬間の状態 (model, data, info) を返して終わる（強化学習で使う）。
    resume=(model, data, info): その状態から続ける。"""
    if resume is None:
        m = mujoco.MjModel.from_xml_string(build_xml(cfg))
        d = mujoco.MjData(m)
    else:
        m, d0, info0 = resume
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = d0.qpos, d0.qvel, d0.act, d0.ctrl
        d.time = d0.time
    ctl = ArmImpedance(m)
    if resume is None:
        d.qpos[ctl.qadr] = PARK_Q
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    gl, gr = m.actuator("gl").id, m.actuator("gr").id
    peg_body = m.body("peg").id
    tip_site, top_site = m.site("peg_tip").id, m.site("peg_top").id
    hole = np.asarray(cfg.hole_xy, float)
    pxy, hxy = np.asarray(est["peg_xy"], float), np.asarray(est["hole_xy"], float)
    yaw_g = float(est["peg_yaw"])
    peg_top_z = TABLE_Z + PEG_LEN
    z_grasp = peg_top_z - GRASP_DEPTH                     # つかむときの TCP の高さ
    tip_below_tcp = PEG_LEN - GRASP_DEPTH                 # TCP から棒の先までの、つかみ方から決まる長さ（推定値）
    approach_z = HOLE_TOP + tip_below_tcp + 0.03          # 穴の上 3 cm に棒の先が来る TCP の高さ
    push_z = HOLE_TOP + tip_below_tcp - 0.045

    stiff_k = np.array([3000.0, 3000.0, 3000.0])
    move_k = np.array([1500.0, 1500.0, 1500.0])
    soft_k = np.array([1200.0, 1200.0, 300.0])
    press = 0.02

    # 段階ごとの目標（時間でつなぐ）
    stage, t, ts = "to_peg", 0.0, 0.0
    start = ctl.tcp(d)
    grip = GRIP_OPEN
    max_f = f_filt = 0.0
    f_hist = []
    contact_time = 0.0
    theta = 0.0
    in_hole_xy = None
    success = grasped = False
    off_mm = tilt_deg = 0.0
    log = {"t": [], "stage": [], "force": [], "tcp": []}
    step = 0
    ft0 = None
    center = np.zeros(2)          # 渦巻きの中心のずらし量（residual のときだけ動く）
    if resume is not None:
        stage, t, ts, grip, grasped = "descend", info0["t"], 0.0, GRIP_CLOSE, True
        off_mm, tilt_deg = info0["off_mm"], info0["tilt_deg"]

    def smooth(a, b, s):
        s = min(max(s, 0.0), 1.0)
        s = 3 * s * s - 2 * s ** 3
        return a + s * (b - a)

    while t < time_limit:
        tcp = ctl.tcp(d)
        tip = d.site_xpos[tip_site].copy()
        f_env = ctl.env_force(d)
        fn = float(np.linalg.norm(f_env))
        depth = HOLE_TOP - tip[2]
        k = move_k
        ctl.R_des = yaw_matrix(yaw_g if stage in ("to_peg", "descend_peg", "close", "lift") else 0.0)

        if stage == "to_peg":
            target = smooth(start, np.array([*pxy, z_grasp + 0.08]), ts / 1.6)
            if ts > 2.0:
                stage, ts, start = "descend_peg", 0.0, tcp
        elif stage == "descend_peg":
            target = smooth(start, np.array([*pxy, z_grasp]), ts / 0.8)
            if ts > 1.0:
                stage, ts = "close", 0.0
        elif stage == "close":
            target = np.array([*pxy, z_grasp])
            grip = GRIP_CLOSE
            if ts > 0.5:
                stage, ts, start = "lift", 0.0, tcp
        elif stage == "lift":
            target = smooth(start, np.array([start[0], start[1], TRAVEL_Z]), ts / 0.8)
            if ts > 1.0:
                # つかめたか：棒が持ち上がっているか
                grasped = d.site_xpos[tip_site][2] > TABLE_Z + 0.05
                R = d.xmat[peg_body].reshape(3, 3)
                tilt_deg = float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), -1, 1))))
                off_mm = float(np.linalg.norm((d.xpos[peg_body] - tcp)[:2]) * 1000)
                if not grasped:
                    stage = "dropped"
                    break
                stage, ts, start = "carry", 0.0, tcp
        elif stage == "carry":
            target = smooth(start, np.array([*hxy, TRAVEL_Z]), ts / 1.8)
            if ts > 2.2:
                stage, ts, start = "lower", 0.0, tcp
        elif stage == "lower":
            target = smooth(start, np.array([*hxy, approach_z]), ts / 1.0)
            if ts > 1.3:
                stage, ts = "descend", 0.0
                if snapshot:
                    dc = mujoco.MjData(m)
                    dc.qpos[:], dc.qvel[:], dc.act[:], dc.ctrl[:] = d.qpos, d.qvel, d.act, d.ctrl
                    dc.time = d.time
                    return (m, dc, dict(t=t, off_mm=off_mm, tilt_deg=tilt_deg))
        elif mode == "stiff" and stage == "descend":
            k = stiff_k
            z = max(approach_z - 0.05 * ts, push_z)
            target = np.array([*hxy, z])
            # 成功の基準はほかのやり方（insert の段階）と同じ
            if depth >= SUCCESS_DEPTH and np.linalg.norm(tip[:2] - hole) < PEG_HALF + cfg.clearance:
                success = True
                if not release:
                    break
                stage, ts, start = "release", 0.0, tcp
        elif stage == "descend":
            k = soft_k
            if ft0 is None or fn < 0.05:
                ft0 = ctl.wrist_ft(d)          # 当たる前の値（グリッパーと棒の重さ）を 0 点にする
            z_cmd = max(approach_z - 0.03 * ts, tcp[2] - press, push_z)
            target = np.array([*hxy, z_cmd])
            if fn > 1.0 and depth < 0.003:
                contact_time += dt
            if contact_time > 0.3:
                stage, ts = "search", 0.0
                search_xy = hxy.copy()
            if depth > 0.004:
                stage, in_hole_xy = "insert", tcp[:2].copy()
        elif stage == "search":
            k = soft_k
            if policy is None or residual:
                if policy is not None:
                    f_w, tq_w = ctl.wrist_ft(d)
                    vxy = policy(dict(f=f_w - ft0[0], tq=tq_w - ft0[1], dxy=tcp[:2] - hxy, t=ts, dt=dt))
                    center = center + np.asarray(vxy) * dt
                    center *= min(1.0, center_limit / max(np.linalg.norm(center), 1e-9))
                r = spiral_pitch * theta / (2 * np.pi)
                theta += spiral_speed * dt / max(r, 0.002)
                r = spiral_pitch * theta / (2 * np.pi)
                search_xy = hxy + center + r * np.array([np.cos(theta), np.sin(theta)])
            else:
                f_w, tq_w = ctl.wrist_ft(d)
                vxy = policy(dict(f=f_w - ft0[0], tq=tq_w - ft0[1], dxy=tcp[:2] - hxy, t=ts, dt=dt))
                search_xy = search_xy + np.asarray(vxy) * dt
            target = np.array([*search_xy, tcp[2] - press])
            if depth > 0.004:
                stage, in_hole_xy = "insert", tcp[:2].copy()
        elif stage == "insert":
            k = np.array([insert_kp_lat, insert_kp_lat, soft_k[2]])
            target = np.array([*in_hole_xy, max(tcp[2] - press, push_z)])
            lateral = np.linalg.norm(tip[:2] - hole)
            if depth >= SUCCESS_DEPTH and lateral < PEG_HALF + cfg.clearance:
                success = True
                if not release:
                    break
                stage, ts, start = "release", 0.0, tcp
        elif stage == "release":
            k = soft_k
            grip = GRIP_OPEN
            target = start if ts < 0.4 else smooth(start, start + np.array([0, 0, 0.12]), (ts - 0.4) / 0.8)
            if ts > 1.4:
                break
        else:
            target = tcp

        kr = insert_kp_rot if stage == "insert" else 300.0
        d.ctrl[:6] = ctl.torque(d, target, k, kp_rot=kr)
        d.ctrl[gl] = d.ctrl[gr] = grip
        mujoco.mj_step(m, d)
        t += dt
        ts += dt
        step += 1
        if stage in ("descend", "search", "insert"):
            f_filt += (dt / 0.01) * (fn - f_filt)
            max_f = max(max_f, f_filt)
            f_hist.append(f_filt)
        if step % 10 == 0:
            log["t"].append(t)
            log["stage"].append(stage)
            log["force"].append(fn)
            log["tcp"].append(tcp)
        if record_every and step % record_every == 0 and renderer_cb is not None:
            renderer_cb(m, d, {"t": t, "phase": stage, "force": fn, "depth": depth, "mode": mode})
        if not np.isfinite(tcp).all():
            break

    tip = d.site_xpos[tip_site]
    return GraspResult(success=success, grasped=grasped, time=t, max_force=max_f,
                       end_force=float(np.mean(f_hist[-500:])) if f_hist else 0.0,
                       in_hand_offset_mm=off_mm, in_hand_tilt_deg=tilt_deg,
                       final_depth=float(HOLE_TOP - tip[2]), stage=stage,
                       final_lateral_mm=float(np.linalg.norm(tip[:2] - hole) * 1000), log=log)
