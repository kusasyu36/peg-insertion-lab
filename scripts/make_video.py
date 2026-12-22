"""提出用の動画（1〜2分）を作る。画面の描画が要るので手元の Mac で実行する。

    PYTHONPATH=. .venv/bin/python scripts/make_video.py
出力: video/peg_in_hole.mp4
"""
import json
import os
import sys

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.control import PARK_Q  # noqa: E402
from peglab.episode import run_episode  # noqa: E402
from peglab.scene import NOMINAL_HOLE, build_xml  # noqa: E402
from peglab.vision import HoleEstimator  # noqa: E402
from peglab.scene import config_from_row as cfg_from_row  # noqa: E402

W, H = 1280, 720
FPS = 30
STEPS_PER_FRAME = int(round(1 / FPS / 0.002))
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
FONT_R = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"


def font(size, bold=True):
    try:
        return ImageFont.truetype(FONT if bold else FONT_R, size)
    except OSError:
        return ImageFont.load_default()


def card(lines, seconds, sub=None):
    img = Image.new("RGB", (W, H), (18, 20, 26))
    d = ImageDraw.Draw(img)
    y = 230 if sub is None else 200
    for i, t in enumerate(lines):
        f = font(54 if i == 0 else 34, bold=(i == 0))
        w = d.textlength(t, font=f)
        d.text(((W - w) / 2, y), t, font=f, fill=(240, 240, 240) if i == 0 else (190, 200, 215))
        y += 80 if i == 0 else 52
    if sub:
        f = font(26, bold=False)
        for t in sub:
            w = d.textlength(t, font=f)
            d.text(((W - w) / 2, y + 20), t, font=f, fill=(150, 160, 175))
            y += 40
    fr = np.asarray(img)
    return [fr] * int(seconds * FPS)


def pct(x):
    return f"{x * 100:.1f} %".replace(".0 %", " %")


def table_card(rows, title, seconds):
    img = Image.new("RGB", (W, H), (18, 20, 26))
    d = ImageDraw.Draw(img)
    d.text((80, 60), title, font=font(44), fill=(240, 240, 240))
    y = 170
    head = ["やり方", "成功率", "最大接触力"]
    xs = [80, 820, 1040]
    for x, t in zip(xs, head):
        d.text((x, y), t, font=font(28), fill=(150, 170, 200))
    y += 60
    for r in rows:
        col = (120, 230, 140) if r[3] else (230, 230, 230)
        for x, t in zip(xs, r[:3]):
            d.text((x, y), t, font=font(30, bold=False), fill=col)
        y += 62
    return [np.asarray(img)] * int(seconds * FPS)


WRITER = None


def emit(frames):
    for f in frames:
        WRITER.append_data(f)


class Sink:
    """frames += [...] と書くと、その場で動画に書き出す。"""

    def __iadd__(self, fs):
        emit(fs)
        return self


class EpisodeFilm:
    """1回の差し込みを、2つのカメラと力のグラフで撮る。"""

    def __init__(self, title, subtitle):
        self.title, self.subtitle = title, subtitle
        self.last = None
        self.forces = []
        self.r = None

    def __call__(self, m, d, info):
        if self.r is None:
            self.r = (mujoco.Renderer(m, 400, 640), mujoco.Renderer(m, 400, 640))
        a, b = self.r
        a.update_scene(d, camera="close")
        b.update_scene(d, camera="side")
        top = np.concatenate([a.render(), b.render()], axis=1)
        self.forces.append(info["force"])
        img = Image.new("RGB", (W, H), (18, 20, 26))
        img.paste(Image.fromarray(top), (0, 70))
        dr = ImageDraw.Draw(img)
        dr.text((24, 14), self.title, font=font(32), fill=(240, 240, 240))
        dr.text((24 + dr.textlength(self.title, font=font(32)) + 24, 22), self.subtitle, font=font(22, bold=False), fill=(170, 180, 195))
        # 力のグラフ（0〜100 N、はみ出しは上端に張り付ける）
        gx, gy, gw, gh = 70, 500, 1170, 190
        dr.rectangle([gx, gy, gx + gw, gy + gh], outline=(70, 75, 85))
        dr.text((gx, gy - 28), "棒が受けている力 [N]", font=font(18, bold=False), fill=(170, 180, 195))
        for v in (0, 50, 100):
            yy = gy + gh - v / 100 * gh
            dr.text((gx - 44, yy - 10), f"{v}", font=font(16, bold=False), fill=(130, 135, 145))
        n = len(self.forces)
        span = 15 * FPS
        pts = []
        for i, f in enumerate(self.forces[-span:]):
            x = gx + i / span * gw
            y = gy + gh - min(f, 100) / 100 * gh
            pts.append((x, y))
        if len(pts) > 1:
            dr.line(pts, fill=(255, 140, 60), width=3)
        status = {"approach": "穴の上へ移動", "descend": "下ろしている", "search": "渦巻き状に探している",
                  "insert": "穴に入った、押し込み中"}.get(info["phase"], info["phase"])
        dr.text((gx + gw - 420, gy - 30), f"t = {info['t']:5.1f} s   {status}", font=font(20), fill=(240, 220, 120))
        self.last = np.asarray(img)
        WRITER.append_data(self.last)
        _ = n

    def finish(self, result, hold=1.5):
        last = Image.fromarray(self.last.copy())
        dr = ImageDraw.Draw(last)
        msg, col = ("成功", (120, 230, 140)) if result.success else ("失敗：押し込めない", (240, 110, 100))
        dr.rounded_rectangle([440, 250, 840, 340], 16, fill=(18, 20, 26))
        w = dr.textlength(msg, font=font(48))
        dr.text((640 - w / 2, 265), msg, font=font(48), fill=col)
        emit([np.asarray(last)] * int(hold * FPS))
        if self.r:
            for r in self.r:
                r.close()
        return []


def film(cfg, est, mode, title, subtitle, time_limit):
    f = EpisodeFilm(title, subtitle)
    res = run_episode(cfg, est, mode, time_limit=time_limit, start_q=PARK_Q,
                      record_every=STEPS_PER_FRAME, renderer_cb=f)
    return f.finish(res), res


def vision_scene(img, est_xy, true_xy, seconds, title):
    """真上のカメラ画像に、AI の推定（緑）と本当の位置（白）を重ねる。"""
    s = 4
    big = Image.fromarray(img).resize((128 * s, 128 * s), Image.NEAREST)
    dr = ImageDraw.Draw(big)
    # 画像の座標: カメラの視野 = 2 * 0.5 * tan(15°) ≈ 0.268 m が 128 px
    fov_m = 2 * 0.5 * np.tan(np.radians(15))

    def to_px(xy):
        u = (-(xy[1] - 0.0) / fov_m + 0.5) * 128 * s
        v = (-(xy[0] - 0.55) / fov_m + 0.5) * 128 * s
        return u, v
    for xy, col, r in [(true_xy, (255, 255, 255), 14), (est_xy, (60, 230, 90), 9)]:
        u, v = to_px(xy)
        dr.line([u - r, v, u + r, v], fill=col, width=3)
        dr.line([u, v - r, u, v + r], fill=col, width=3)
    img2 = Image.new("RGB", (W, H), (18, 20, 26))
    img2.paste(big, (60, 120))
    d = ImageDraw.Draw(img2)
    d.text((60, 40), title, font=font(36), fill=(240, 240, 240))
    err = np.linalg.norm(np.asarray(est_xy) - np.asarray(true_xy)) * 1000
    txt = ["真上のカメラ画像（128×128）", "白い十字：本当の穴の中心", "緑の十字：CNN が当てた中心",
           f"ずれ：{err:.2f} mm", "", "学習：3000 枚、色と照明はばらばら", f"200 回の試験で平均 {json.load(open('results/summary.json'))['test_est']['mean']:.2f} mm のずれ"]
    for i, t in enumerate(txt):
        d.text((640, 150 + i * 52), t, font=font(30, bold=False), fill=(220, 225, 235))
    return [np.asarray(img2)] * int(seconds * FPS)


def main():
    global WRITER
    os.makedirs("video", exist_ok=True)
    out = "video/peg_in_hole.mp4"
    WRITER = imageio.get_writer(out, fps=FPS, quality=8, macro_block_size=8)
    est = HoleEstimator()
    te = np.load("data/test.npz")
    ts = np.load("data/test_shift.npz")
    frames = Sink()
    frames += card(["穴に棒を差し込むロボット", "AI で穴を見つけ、インピーダンス制御で差し込む"], 4,
                   sub=["MuJoCo シミュレーション、6 関節の自作アーム", "棒は 2 cm 角、穴とのすき間は片側 0.5 mm"])

    i = 0
    cfg = cfg_from_row(te["cfgs"][i])
    vis = est(te["imgs"][i])
    frames += card(["1. AI を使わない場合", "穴の位置は「だいたい」しか分からない（最大 3 cm ずれる）"], 3)
    fr, _ = film(cfg, NOMINAL_HOLE, "stiff", "AI なし ＋ 固い位置制御", "だいたいの位置へまっすぐ押し込む", 7.0)
    frames += fr

    frames += card(["2. AI で穴の位置を当てる", "真上のカメラ画像から、CNN が穴の中心を推定する"], 3)
    frames += vision_scene(te["imgs"][i], vis, cfg.hole_xy, 6, "AI による穴の位置の推定")
    fr, _ = film(cfg, vis, "compliant", "AI ＋ インピーダンス制御", "推定した位置へ、柔らかく下ろす", 10.0)
    frames += fr

    j = 56
    cfg2 = cfg_from_row(ts["cfgs"][j])
    vis2 = est(ts["imgs"][j])
    err2 = np.linalg.norm(vis2 - np.array(cfg2.hole_xy)) * 1000
    frames += card(["3. カメラの取り付けが少しずれたら？", f"AI の推定が {err2:.1f} mm ずれる（すき間は 0.5 mm）"], 3.5,
                   sub=["カメラを 3 mm 以内で動かし、0.4° 以内で傾けた画像で試験"])
    fr, _ = film(cfg2, vis2, "stiff", "AI ＋ 固い位置制御", "穴の縁に当たり、強い力で押した棒が傾いて倒れる", 7.0)
    frames += fr
    fr, _ = film(cfg2, vis2, "compliant", "AI ＋ インピーダンス制御", "縁に当たったら、軽く押しつけながら渦巻き状に探す", 14.0)
    frames += fr

    S = json.load(open("results/summary.json"))

    def row(test, cond, label, good=False):
        r = S[test][cond]
        return (label, pct(r["rate"]), f"{r['max_force_med']:.0f} N", good)
    frames += table_card([
        row("test", "C_vision_stiff", "ふつう：AI ＋ 固い制御"),
        row("test", "D_vision_impedance", "ふつう：AI ＋ インピーダンス制御＋探索", True),
        row("test_shift", "C_vision_stiff", "カメラのずれ：AI ＋ 固い制御"),
        row("test_shift", "F_vision_stiff_search", "カメラのずれ：AI ＋ 固い制御＋探索"),
        row("test_shift", "G_vision_impedance_nosearch", "カメラのずれ：AI ＋ インピーダンス、探索なし"),
        row("test_shift", "D_vision_impedance", "カメラのずれ：AI ＋ インピーダンス制御＋探索", True),
    ], "200 回ずつの比較（最大接触力は中央値）", 9)
    frames += card(["AI が「だいたい」を当て、", "インピーダンス制御が最後の数ミリを埋める"], 4)

    WRITER.close()
    r = imageio.get_reader(out)
    print(out, f"{r.count_frames() / FPS:.1f} s")


if __name__ == "__main__":
    main()
