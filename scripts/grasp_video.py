"""提出用の動画（2 分前後）を作る。画面の描画が要るので手元の Mac で実行する。

    PYTHONPATH=. .venv/bin/python scripts/grasp_video.py
出力: video/grasp_insert.mp4。FAKE_RENDER=1 なら 3D の描画を灰色で代用し、流れだけを確かめる。
"""
import io
import json
import os
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.grasp import HOLE_TOP, run_grasp_episode  # noqa: E402
from peglab.scene_grasp import CAM_CENTER, CAM_FOVY, CAM_H, config_from_row  # noqa: E402
from scripts.grasp_eval import CONDS, make_policy  # noqa: E402

W, H, FPS = 1280, 720, 30
STEPS = int(round(1 / FPS / 0.002))
FAKE = os.environ.get("FAKE_RENDER") == "1"
BG, FG, SUB = (18, 20, 26), (240, 240, 240), (170, 180, 195)
GREEN, RED, YEL = (120, 230, 140), (240, 110, 100), (240, 220, 120)
STAGE = {"to_peg": "棒の上へ移動", "descend_peg": "棒へ下りる", "close": "つかむ", "lift": "持ち上げる", "carry": "穴の上へ運ぶ",
         "lower": "穴へ近づく", "descend": "下ろす", "search": "穴を探す", "insert": "差し込む", "release": "手を離す"}
NAME = {"stiff": "固い位置制御", "spiral": "渦巻き探索（調整前）", "spiral_tuned": "渦巻き探索（調整後）", "touch": "触覚の方策（提案）"}
OUT = None
TEST = os.environ.get("VIDEO_TEST", "g_test_shift")
SUMMARY = os.environ.get("SUMMARY", "results/g_summary.json")


def font(size, bold=True):
    return ImageFont.truetype(f"/System/Library/Fonts/ヒラギノ角ゴシック {'W6' if bold else 'W3'}.ttc", size)


def emit(img, sec=None):
    a = np.asarray(img)
    for _ in range(1 if sec is None else int(sec * FPS)):
        OUT.append_data(a)


def card(title, lines, sec):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = 330 - 32 * len(lines)
    d.text((W / 2, y), title, font=font(48), fill=FG, anchor="mm")
    for i, t in enumerate(lines):
        d.text((W / 2, y + 90 + i * 54), t, font=font(29, False), fill=SUB, anchor="mm")
    emit(im, sec)


class Cam:
    def __init__(self, h, w):
        self.h, self.w, self.r = h, w, None

    def __call__(self, m, d, cam):
        if FAKE:
            return np.full((self.h, self.w, 3), 90, np.uint8)
        if self.r is None:
            import mujoco
            self.r = mujoco.Renderer(m, self.h, self.w)
        self.r.update_scene(d, camera=cam)
        return self.r.render()


def trial(test, i):
    e = np.load(f"results/g_est_{test}.npz")
    return (config_from_row(np.load(f"data/{test}.npz")["cfgs"][i]),
            dict(peg_xy=e["peg_xy"][i], peg_yaw=float(e["peg_yaw"][i]), hole_xy=e["hole_xy"][i]))


def run(cfg, est, cond, cb, release=True, seed=0, every=STEPS):
    mode, sp, pol, ctl = CONDS[cond]
    return run_grasp_episode(cfg, est, mode=mode, policy=make_policy(pol, ctl, 1_000_000 + seed), residual=True, release=release,
                             time_limit=30, record_every=every, renderer_cb=cb, **sp)


def path_view(size, cfg, est, pts, span=0.024):
    """真上から見た、棒の先の動き。"""
    im = Image.new("RGB", (size, size), (30, 33, 41))
    d = ImageDraw.Draw(im)
    hole = np.array(cfg.hole_xy)

    def px(q):
        v = (np.asarray(q) - hole) / span
        return size * (0.5 - v[1]), size * (0.5 - v[0])
    if len(pts) > 1:
        d.line([px(q) for q in pts], fill=(255, 150, 70), width=2)
    for q, col in ((hole, (255, 255, 255)), (est["hole_xy"], (60, 230, 90))):
        x, y = px(q)
        d.line([x - 9, y, x + 9, y], fill=col, width=3)
        d.line([x, y - 9, x, y + 9], fill=col, width=3)
    return im


def full_film(test, i, cond, title):
    """つかむところから手を離すところまで、等速で見せる。"""
    cfg, est = trial(test, i)
    a, b = Cam(440, 780), Cam(440, 500)
    F, P = [], []
    last = [None]

    def cb(m, d, info):
        im = Image.new("RGB", (W, H), BG)
        im.paste(Image.fromarray(a(m, d, "close")), (0, 64))
        im.paste(Image.fromarray(b(m, d, "side")), (780, 64))
        dr = ImageDraw.Draw(im)
        dr.text((24, 32), title, font=font(29), fill=FG, anchor="lm")
        dr.text((W - 24, 32), f"等速　{info['t']:4.1f} 秒", font=font(22, False), fill=SUB, anchor="rm")
        F.append(info["force"])
        if info["phase"] in ("search", "insert"):
            P.append(d.site("peg_tip").xpos[:2].copy())
        keys = list(STAGE)
        for k, s in enumerate(keys):
            x, on = 24 + k * 124, s == info["phase"]
            dr.rounded_rectangle([x, 516, x + 116, 546], 6, fill=(60, 110, 170) if on else (38, 42, 52))
            dr.text((x + 58, 531), STAGE[s], font=font(14, on), fill=FG if on else SUB, anchor="mm")
        x0, y0, w, h = 70, 582, 950, 112
        dr.rectangle([x0, y0, x0 + w, y0 + h], outline=(70, 75, 85))
        dr.text((x0, y0 - 14), "棒が穴や台から受ける力 [N]（目盛りは 0〜50）", font=font(15, False), fill=SUB, anchor="lm")
        pts = [(x0 + k / (20 * FPS) * w, y0 + h - min(f, 50) / 50 * h) for k, f in enumerate(F[-20 * FPS:])]
        if len(pts) > 1:
            dr.line(pts, fill=(255, 140, 60), width=2)
        im.paste(path_view(150, cfg, est, P), (1090, 562))
        dr.text((1080, 637), "真上から\n白：穴\n緑：推定", font=font(12, False), fill=SUB, anchor="rm")
        last[0] = im
        emit(im)
    r = run(cfg, est, cond, cb, seed=i)
    dr = ImageDraw.Draw(last[0])
    dr.rounded_rectangle([500, 240, 780, 320], 14, fill=BG)
    dr.text((640, 280), "成功" if r.success else "失敗", font=font(44), fill=GREEN if r.success else RED, anchor="mm")
    emit(last[0], 1.5)
    print("full", test, i, cond, r.success, round(r.time, 1))


def zoom(a, w, h, keep=None):
    """穴のまわりを拡大し、暗い照明の配置でも見えるように明るさをそろえる（見た目だけの処理）。"""
    H0, W0 = a.shape[:2]
    a = a[int(H0 * .30):int(H0 * .95), int(W0 * .06):int(W0 * .71)].astype(float) / 255
    g = float(np.clip(np.log(.42) / np.log(max(a[a.max(-1) > .06].mean(), .05)), .5, 1.0)) if (a.max(-1) > .06).any() else 1.0
    if keep is not None:                  # 1 本の中では最初のコマの明るさに固定し、ちらつきを防ぐ
        g = keep.setdefault("g", g)
    return Image.fromarray((a ** g * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)


def split_film(test, i, conds, sec_max=16):
    """同じ配置で、下ろし始めた瞬間をそろえて 4 つのやり方を並べる。"""
    cfg, est = trial(test, i)
    pw, ph, clips, keep = W // 2, 318, [], {}
    for c in conds:
        cam, fr, pts = Cam(600, 1208), [], []

        def cb(m, d, info):
            if info["phase"] not in ("descend", "search", "insert"):
                return
            if info["phase"] != "descend":
                pts.append(d.site("peg_tip").xpos[:2].copy())
            im = zoom(cam(m, d, "close"), pw, ph, keep)
            im.paste(path_view(130, cfg, est, pts), (pw - 138, ph - 138))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=93)
            fr.append(b.getvalue())
        r = run(cfg, est, c, cb, release=False, seed=i)
        clips.append((c, fr, r))
        print("split", i, c, r.success, round(r.time, 1), len(fr))
    n = min(int(sec_max * FPS), max(len(f) for _, f, _ in clips) + FPS)
    err = np.linalg.norm(est["hole_xy"] - np.array(cfg.hole_xy)) * 1000
    for k in range(n):
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text((24, 26), f"同じ配置での比較（AI の推定が {err:.1f} mm ずれた例）", font=font(24), fill=FG, anchor="lm")
        dr.text((W - 24, 26), "等速・下ろし始めた瞬間をそろえて表示", font=font(17, False), fill=SUB, anchor="rm")
        for q, (c, fr, r) in enumerate(clips):
            x, y = (q % 2) * pw, 52 + (q // 2) * 334
            im.paste(Image.open(io.BytesIO(fr[min(k, len(fr) - 1)])), (x, y))
            done = k >= len(fr) and r.success
            dr.rectangle([x, y, x + 400, y + 34], fill=BG)
            dr.text((x + 12, y + 17), f"{NAME[c]}　{min(k, len(fr)) / FPS:4.1f} 秒", font=font(20), fill=GREEN if done else FG, anchor="lm")
            if done:
                dr.rounded_rectangle([x + pw - 150, y + 8, x + pw - 12, y + 58], 12, fill=BG)
                dr.text((x + pw - 81, y + 33), "入った", font=font(28), fill=GREEN, anchor="mm")
        emit(im)
    emit(im, 1.5)


def vision(test, i, sec):
    cfg, est = trial(test, i)
    img = np.load(f"data/{test}.npz")["imgs"][i]
    n, s = img.shape[0], 560
    big = Image.fromarray(img).resize((s, s), Image.NEAREST)
    d = ImageDraw.Draw(big)

    def px(q, z):                       # z: 見えている面の高さ（穴はブロックの上面、棒は棒の上端）
        fov = 2 * (CAM_H - z) * np.tan(np.radians(CAM_FOVY / 2))
        return s * (0.5 - (q[1] - CAM_CENTER[1]) / fov), s * (0.5 - (q[0] - CAM_CENTER[0]) / fov)
    for q, z, col in ((est["hole_xy"], HOLE_TOP, (60, 230, 90)), (est["peg_xy"], 0.10, (90, 190, 255))):
        x, y = px(q, z)
        d.ellipse([x - 22, y - 22, x + 22, y + 22], outline=col, width=4)
    im = Image.new("RGB", (W, H), BG)
    im.paste(big, (50, 110))
    d = ImageDraw.Draw(im)
    d.text((50, 56), "AI ①　画像から、穴と棒の場所を当てる", font=font(36), fill=FG, anchor="lm")
    S = json.load(open(SUMMARY))
    T = ["真上のカメラ画像 1 枚を CNN に入力", "緑：穴の位置の推定", "青：棒の位置の推定（棒の向きも同時に当てる）", "",
         f"ふつうのカメラ：穴の誤差は平均 {S['g_test']['hole_err_mean']:.1f} mm",
         f"カメラの取り付けがずれると：平均 {S['g_test_shift']['hole_err_mean']:.1f} mm", "",
         "穴とのすき間は片側 0.5 mm。", "数ミリのずれは、触って探すしかない。"]
    for k, t in enumerate(T):
        d.text((650, 150 + k * 52), t, font=font(25, False), fill=FG, anchor="lm")
    emit(im, sec)


def table(sec):
    S = json.load(open(SUMMARY))
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((70, 70), "結果：200 個の配置で 1 回ずつ", font=font(38), fill=FG, anchor="lm")
    xs = [70, 560, 800, 1010]
    for x, t in zip(xs, ("やり方", "ふつうのカメラ", "カメラずれ", "探す時間（ずれ）")):
        d.text((x, 150), t, font=font(22), fill=(150, 170, 200), anchor="lm")
    for k, c in enumerate(("stiff", "spiral", "spiral_tuned", "touch")):
        a, b = S["g_test"]["conds"][c], S["g_test_shift"]["conds"][c]
        t = f"{b['search_med']:.1f} 秒" if b["search_med"] and c != "stiff" else "−"
        for x, v in zip(xs, (NAME[c], f"{a['rate'] * 100:.1f} %", f"{b['rate'] * 100:.1f} %", t)):
            d.text((x, 220 + k * 72), v, font=font(29, c == "touch"), fill=GREEN if c == "touch" else FG, anchor="lm")
    d.text((70, 560), "探す時間は、穴の縁に触れてから入るまで（成功した回の中央値）。", font=font(21, False), fill=SUB, anchor="lm")
    d.text((70, 596), "カメラのずれは、最大 3 mm の位置ずれと 0.4° の傾き。学習には使っていない。", font=font(21, False), fill=SUB, anchor="lm")
    emit(im, sec)


def main():
    global OUT
    os.makedirs("video", exist_ok=True)
    path = "scratch/fake.mp4" if FAKE else "video/grasp_insert.mp4"
    OUT = imageio.get_writer(path, fps=FPS, quality=8, macro_block_size=8)
    e, c = np.load(f"results/g_est_{TEST}.npz")["hole_xy"], np.load(f"data/{TEST}.npz")["cfgs"][:, :2]
    err = np.linalg.norm(e - c, axis=1)
    order = np.argsort(np.abs(err - np.median(err)))      # 推定のずれが中央値に近い配置を使う（結果を見て選ばない）
    card("見て、つかんで、触って差し込む", ["2 cm 角の棒を、片側 0.5 mm のすき間の穴へ", "画像の AI ＋ 触覚の AI ＋ インピーダンス制御"], 3.5)
    full_film(TEST, int(order[0]), "touch", "つかむ → 運ぶ → 探す → 差し込む → 離す")
    vision(TEST, int(order[0]), 8)
    card("AI ②　触れた感触から、穴の場所を当てる", ["手首の力・トルクと手先の動きの履歴を、小さなニューラルネットに入れる", "当てた場所へ、渦巻きの中心を動かしながら探す", "センサーの値には、本物を想定した雑音を加えている"], 7)
    split_film(TEST, int(order[1]), ("stiff", "spiral", "spiral_tuned", "touch"))
    split_film(TEST, int(order[2]), ("stiff", "spiral", "spiral_tuned", "touch"))
    card("うまくいかなかったこと", ["試行錯誤で動きを丸ごと学習：一直線に走り、外すと台から落ちた（成功は約半分）", "渦巻きの中心だけを学習：渦巻きをきちんと調整すると、速さはほぼ同じだった", "そこで、触れた感触から穴の場所を当てる学習に変えた"], 9)
    table(9)
    card("だいたいの場所は目で、最後の数ミリは手の感覚で", ["MuJoCo シミュレーション・自作の 6 関節アーム"], 4)
    OUT.close()
    print(path, f"{imageio.get_reader(path).count_frames() / FPS:.1f} 秒")


if __name__ == "__main__":
    main()
