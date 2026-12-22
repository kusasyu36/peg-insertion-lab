"""1回の差し込みを最初から最後まで動かす。

手順
  1. 穴の推定位置の真上（穴の上面から 4 cm 上）へ動く
  2. 下ろす
     - stiff（固い位置制御）: 推定位置の真下へ、まっすぐ固く押し込む
     - compliant（インピーダンス制御）: 横も縦も柔らかくして、軽く押しつけながら下ろす。
       穴の縁に当たって止まったら、推定位置の周りを渦巻き状に探る。
  3. 先端が穴の上面より 30 mm 深く入れば成功
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .control import HOME_Q, PARK_Q, ImpedanceController
from .scene import HOLE_DEPTH, PEG_HALF, SceneConfig, build_xml

HOLE_TOP = HOLE_DEPTH            # 穴の上面の高さ（机の面 z=0 から）
SUCCESS_DEPTH = 0.030            # これだけ入れば成功 [m]


@dataclass
class EpisodeResult:
    success: bool
    time: float                  # 成功までの時間（失敗なら打ち切り時間）
    max_force: float             # 棒が受けた接触力の最大 [N]
    final_depth: float           # 穴の上面からの深さ [m]（正なら穴の中）
    est_error_mm: float          # 推定位置の誤差 [mm]
    log: dict = field(default_factory=dict)
    end_force: float = 0.0       # 最後の 1 秒の接触力の平均 [N]（押しつけ続けている力）
    max_tilt_deg: float = 0.0    # 棒の傾きの最大 [度]
    spiral_radius_mm: float = 0.0  # 渦巻き探索で指令した半径 [mm]
    tip_radius_mm: float = 0.0     # 探索中に先端が推定位置から実際に離れた最大距離 [mm]
    tip_hole_min_mm: float = 0.0   # 探索中に先端が穴の中心へ最も近づいた距離 [mm]


def run_episode(cfg: SceneConfig, est_xy, mode: str = "compliant", time_limit: float = 15.0,
                spiral_pitch: float = 0.0015, spiral_speed: float = 0.02,
                record_every: int = 0, renderer_cb=None, start_q=None) -> EpisodeResult:
    """est_xy: 穴の位置の推定値。
    mode:
      'stiff'              固い制御で、推定位置の真下へまっすぐ押し込む
      'compliant'          インピーダンス制御＋渦巻き探索（提案）
      'stiff_search'       固い制御＋渦巻き探索（探索の効果と、柔らかさの効果を分けるための比較）
      'compliant_nosearch' インピーダンス制御だけで探索しない（同上）
    record_every>0 なら、その歩数ごとに renderer_cb(model, data, info) を呼ぶ（動画用）。"""
    m = mujoco.MjModel.from_xml_string(build_xml(cfg))
    d = mujoco.MjData(m)
    d.qpos[:6] = HOME_Q if start_q is None else start_q
    mujoco.mj_forward(m, d)
    ctl = ImpedanceController(m)
    dt = m.opt.timestep
    est = np.asarray(est_xy, float)
    hole = np.asarray(cfg.hole_xy, float)

    stiff_k = np.array([3000.0, 3000.0, 3000.0])
    soft_k = np.array([1200.0, 1200.0, 300.0])
    # K は加速度の次元のゲイン [1/s²]。実際の剛性は Λ K（Λ: タスク空間の慣性、この姿勢で約 3.5〜7.6 kg）
    press = 0.02                       # 押しつけ: ばねの目標を先端より 2 cm 下に置く（柔らかい制御で約 20 N）
    approach_z = HOLE_TOP + 0.04
    push_z = HOLE_TOP - 0.045          # 柔らかいばねの目標を穴の底より下に置く → 軽く押しつける

    phase = "approach"
    t = 0.0
    t_phase = 0.0
    start = ctl.tip_pos(d)
    max_f = 0.0
    f_filt = 0.0                       # 力センサーの値に 10 ms のローパスをかけたもの（衝突の一瞬のとがりを除く）
    contact_time = 0.0
    theta = 0.0
    in_hole_xy = None
    log = {"t": [], "tip": [], "force": [], "phase": [], "target": []}
    f_hist = []
    max_tilt = 0.0
    r_reached = 0.0
    tip_r = 0.0
    tip_hole = np.inf
    step = 0
    success = False

    while t < time_limit:
        tip = ctl.tip_pos(d)
        f = ctl.contact_force(d)
        fn = float(np.linalg.norm(f))
        depth = HOLE_TOP - tip[2]

        if phase == "approach":
            s = min(t_phase / (1.5 if start_q is None else 2.2), 1.0)
            s = 3 * s**2 - 2 * s**3                       # なめらかな補間
            goal = np.array([est[0], est[1], approach_z])
            target = start + s * (goal - start)
            k = stiff_k
            if t_phase > 1.8 + (0.7 if start_q is not None else 0.0):
                phase, t_phase = "descend", 0.0
                start = tip.copy()
        elif mode == "stiff":
            # 5 cm/s でまっすぐ押し込む
            z = max(approach_z - 0.05 * t_phase, HOLE_TOP - SUCCESS_DEPTH - 0.005)
            target = np.array([est[0], est[1], z])
            k = stiff_k
            phase = "descend"
        else:
            # 固い制御＋探索: 横だけ固く、縦は D と同じ柔らかさ（押しつけ力を D とそろえ、横の固さだけの違いにする）
            k = np.array([3000.0, 3000.0, 300.0]) if mode == "stiff_search" else soft_k
            z_cmd = max(approach_z - 0.03 * t_phase, tip[2] - press, push_z)   # 3 cm/s で下ろす
            if phase == "descend":
                target = np.array([est[0], est[1], z_cmd])
                if fn > 1.0 and depth < 0.003:
                    contact_time += dt
                if contact_time > 0.3 and mode != "compliant_nosearch":   # 穴の縁に当たって止まった → 探索へ
                    phase, t_phase = "search", 0.0
                if depth > 0.004:
                    phase, in_hole_xy = "insert", tip[:2].copy()
            elif phase == "search":
                # アルキメデスの渦巻き r = pitch * θ / 2π を、ほぼ一定の速さでなぞる
                r = spiral_pitch * theta / (2 * np.pi)
                theta += spiral_speed * dt / max(r, 0.002)
                r = spiral_pitch * theta / (2 * np.pi)
                r_reached = r
                tip_r = max(tip_r, float(np.linalg.norm(tip[:2] - est)))
                tip_hole = min(tip_hole, float(np.linalg.norm(tip[:2] - hole)))
                off = r * np.array([np.cos(theta), np.sin(theta)])
                target = np.array([est[0] + off[0], est[1] + off[1], tip[2] - press])
                if depth > 0.004:
                    phase, in_hole_xy = "insert", tip[:2].copy()
            else:  # insert: 横は今の位置のまま柔らかく、下へ押し込む
                target = np.array([in_hole_xy[0], in_hole_xy[1], max(tip[2] - press, push_z)])

        d.ctrl[:] = ctl.torque(d, target, k)
        mujoco.mj_step(m, d)
        t += dt
        t_phase += dt
        step += 1
        f_filt += (dt / 0.01) * (fn - f_filt)
        max_f = max(max_f, f_filt)
        f_hist.append(f_filt)
        Rm = d.site_xmat[ctl.site_id]
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(Rm[8], -1, 1)))))

        if step % 10 == 0:
            log["t"].append(t)
            log["tip"].append(tip.copy())
            log["force"].append(f.copy())
            log["phase"].append(phase)
            log["target"].append(target.copy())
        if record_every and step % record_every == 0 and renderer_cb is not None:
            renderer_cb(m, d, {"t": t, "phase": phase, "force": fn, "depth": depth, "mode": mode})

        lateral = np.linalg.norm(tip[:2] - hole)
        if depth >= SUCCESS_DEPTH and lateral < PEG_HALF + cfg.clearance:
            success = True
            break
        if not np.isfinite(tip).all():
            break

    return EpisodeResult(
        success=success, time=t, max_force=max_f,
        final_depth=float(HOLE_TOP - ctl.tip_pos(d)[2]),
        est_error_mm=float(np.linalg.norm(est - hole) * 1000), log=log,
        end_force=float(np.mean(f_hist[-int(1.0 / dt):])) if f_hist else 0.0,
        max_tilt_deg=max_tilt, spiral_radius_mm=r_reached * 1000,
        tip_radius_mm=tip_r * 1000, tip_hole_min_mm=(tip_hole * 1000 if np.isfinite(tip_hole) else -1.0),
    )
