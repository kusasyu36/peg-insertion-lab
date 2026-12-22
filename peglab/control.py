"""タスク空間のインピーダンス制御（操作空間制御）。

棒の先端に、目標の位置と姿勢へ向かう「ばね」と「ダンパー」を付けたようにふるまわせる。
    F = Λ(q) [ K (x_d - x) - D v ]
    τ = Jᵀ F + h(q, q̇) + (I - Jᵀ J̄ᵀ) τ_null
h はコリオリ・遠心力・重力の項（MuJoCo の qfrc_bias）。Λ はタスク空間の慣性行列。
K を大きくすると位置制御に近く固い動き、小さくすると柔らかい動きになる。
"""
import mujoco
import numpy as np

HOME_Q = np.array([0.0, -0.845, 1.081, -0.236, 0.0, 0.0])
PARK_Q = np.array([1.3, -0.845, 1.081, -0.236, 0.0, 0.0])   # カメラの視野から外した待機姿勢


class ImpedanceController:
    def __init__(self, model: mujoco.MjModel, site: str = "peg_tip"):
        self.m = model
        self.site_id = model.site(site).id
        self.peg_geom = model.geom("peg").id
        self.nv = model.nv
        self.jacp = np.zeros((3, self.nv))
        self.jacr = np.zeros((3, self.nv))
        self.M = np.zeros((self.nv, self.nv))
        self.R_des = np.eye(3)          # 棒を真下に向けた姿勢
        self.q_null = HOME_Q.copy()

    # ---- 状態の読み取り ----
    def tip_pos(self, d):
        return d.site_xpos[self.site_id].copy()

    def tip_vel(self, d):
        mujoco.mj_jacSite(self.m, d, self.jacp, self.jacr, self.site_id)
        return self.jacp @ d.qvel, self.jacr @ d.qvel

    def contact_force(self, d) -> np.ndarray:
        """棒が受けている接触力の合計（ワールド座標、N）。"""
        total = np.zeros(3)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self.peg_geom not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(self.m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]   # 接触座標 → ワールド
            total += fw if c.geom2 == self.peg_geom else -fw
        return total

    # ---- 制御則 ----
    def torque(self, d, x_des, kp_pos, kp_rot=300.0, zeta=1.0, f_ff=None):
        """kp_pos: 位置のゲイン [1/s²]（3要素。実際の剛性は Λ・kp_pos）。f_ff: 先端に足す力 [N]。"""
        m = self.m
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site_id)
        J = np.vstack([self.jacp, self.jacr])
        mujoco.mj_fullM(m, d, self.M)
        Minv = np.linalg.inv(self.M)
        Lam_inv = J @ Minv @ J.T
        Lam = np.linalg.inv(Lam_inv + 1e-4 * np.eye(6))

        x = d.site_xpos[self.site_id]
        R = d.site_xmat[self.site_id].reshape(3, 3)
        e_p = x_des - x
        # 姿勢の誤差（回転行列の列ベクトルの外積の和）
        e_r = 0.5 * sum(np.cross(R[:, i], self.R_des[:, i]) for i in range(3))
        v = J @ d.qvel

        kp = np.concatenate([np.asarray(kp_pos, float), np.full(3, kp_rot)])
        kd = 2.0 * zeta * np.sqrt(kp)                 # 臨界減衰に近い減衰（質量で正規化した形）
        acc = kp * np.concatenate([e_p, e_r]) - kd * v
        F = Lam @ acc
        if f_ff is not None:
            F[:3] += f_ff
        tau = J.T @ F + d.qfrc_bias
        # 余った自由度は、楽な姿勢に寄せる（ヌル空間の制御）
        Jbar = Minv @ J.T @ Lam
        N = np.eye(self.nv) - J.T @ Jbar.T
        tau_null = 20.0 * (self.q_null - d.qpos) - 4.0 * d.qvel
        tau += N @ tau_null
        return tau
