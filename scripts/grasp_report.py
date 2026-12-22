"""提出用レポート（PDF、つかんで差し込む版）を作る。

    ACCOUNT=<アカウント名> PYTHONPATH=. .venv/bin/python scripts/grasp_report.py
出力: report/PAI応用2最終課題_<ACCOUNT>.pdf
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# フォントを PDF に埋め込む（読む側にフォントが無くても日本語が出るように）
pdfmetrics.registerFont(TTFont("JP", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"))
F = "JP"
H1 = ParagraphStyle("h1", fontName=F, wordWrap="CJK", fontSize=17, leading=24, spaceAfter=6, alignment=TA_CENTER)
H2 = ParagraphStyle("h2", fontName=F, wordWrap="CJK", fontSize=13, leading=19, spaceBefore=10, spaceAfter=4,
                    textColor=colors.HexColor("#1F3A5F"))
B = ParagraphStyle("b", fontName=F, wordWrap="CJK", fontSize=9.8, leading=15.5)
S = ParagraphStyle("s", fontName=F, wordWrap="CJK", fontSize=8.5, leading=12, textColor=colors.HexColor("#555555"))
C = ParagraphStyle("c", fontName=F, wordWrap="CJK", fontSize=8.5, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))


def p(t, st=B):
    return Paragraph(t, st)


def fig(path, w_mm, caption):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return [Image(path, width=w_mm * mm, height=w_mm * mm * h / w), p(caption, C), Spacer(1, 4)]


def table(rows, widths):
    t = Table(rows, colWidths=[w * mm for w in widths])
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), F, 8.8), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0B8C4")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]))
    return t


def pct(x):
    return f"{x * 100:.1f} %".replace(".0 %", " %")


def main():
    acc = os.environ.get("ACCOUNT", "account")
    S = json.load(open("results/g_summary.json"))
    N, X = S["g_test"], S["g_test_shift"]
    E = json.load(open("results/g_estimate.json"))
    tc, sp, nf, st, s0 = (X["conds"][k] for k in ("touch", "spiral_tuned", "touch_noft", "stiff", "spiral"))
    A, Q = X["pairs"]["touch_vs_spiral_tuned"], X["pairs"]["touch_vs_touch_noft"]
    os.makedirs("report", exist_ok=True)
    out = f"report/PAI応用2最終課題_{acc}.pdf"
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
                            title="見て、つかんで、触って差し込む", author="")
    s = [p("見て、つかんで、触って差し込む<br/>すき間 0.5 mm のペグ・イン・ホール", H1), Spacer(1, 3)]
    s += [p("1. 課題の概要と目的", H2), p(
        "ロボットアームが、机の上の四角い棒（2 cm 角、長さ 10 cm）をつかみ、向きを合わせて運び、ブロックの穴に差し込んで手を離すまでを、シミュレーションで実現した。"
        "穴とのすき間は片側 0.5 mm しかない。棒と穴の場所は毎回変わる。<br/>"
        "だいたいの場所はカメラ画像の AI で分かるが、カメラの取り付けが少しずれるだけで数ミリ外れる。人が鍵を鍵穴に入れるときのように、"
        "<b>最後の数ミリを「触れた感触」で埋める</b>ことが、この作品の目的である。部品の組み立てやコネクターの差し込みのように、見るだけでは精度が足りない作業を想定した。")]
    if os.path.exists("figures/scene.png"):
        s += fig("figures/scene.png", 172, "図1　動作の流れ。左から、つかむ、運ぶ、穴を探す、手を離す")
    s += [p("2. 環境", H2), p(
        "物理シミュレーターは MuJoCo を使った。アームは 6 関節で、各関節をトルクで動かす。先端に 2 本指のグリッパーと、手首の力覚センサーを付けた。"
        "棒は手先に固定しておらず、指との摩擦だけで持っている。そのため、つかむ位置がずれたり、当たったときに手の中で傾いたりする。"
        "棒と穴の位置、棒の向き、色、照明は試行ごとに乱数で変えた。制限時間は全工程で 30 秒とした。"
        "棒の先が 30 mm 以上奥まで入り、<b>手を離したあとも入ったまま</b>なら成功とする。")]
    s += [p("3. 方法", H2), p("<b>3.1 目：画像から穴と棒の場所を当てる CNN</b>"), p(
        "真上のカメラ画像 1 枚から、穴の位置、棒の位置、棒の向きを同時に推定する。学習データはシミュレーターで描いた画像である。"
        f"穴の誤差は、ふつうのカメラで平均 {N['hole_err_mean']:.2f} mm だった。学習に使っていない「カメラの取り付けのずれ」（最大 3 mm の移動と 0.4° の傾き）を加えると、"
        f"平均 {X['hole_err_mean']:.1f} mm、最大 {X['hole_err_max']:.1f} mm に広がる。このとき棒の位置の推定も外れるので、つかむ位置もずれる。"
        "探索は、穴の推定のずれと、つかむ位置のずれの両方を取り返さなければならない。"),
        p("<b>3.2 腕：タスク空間のインピーダンス制御</b>"), p(
        "指の間の点が、目標の位置と姿勢にばねとダンパーでつながっているように動かす。タスク空間の慣性行列 Λ = (J M⁻¹ J^T)⁻¹ を毎ステップ計算し、"
        "τ = J^T Λ [K e − D v] + h + τ_null を出す。h は重力・コリオリ力・遠心力の項である。運ぶときは硬く、差し込むときは縦を特に柔らかくする。"),
        p("<b>3.3 渦巻き探索</b>"), p(
        "棒が穴の縁に触れたら、軽く押しつけながら渦巻き状に動かして穴を探す。間隔と速さは、学習用の配置で 30 通りほどを比べて決めた（間隔 0.8 mm、13 cm/s）。"),
        p("<b>3.4 触覚：触れた感触から穴の場所を当てるネットワーク（提案）</b>"), p(
        "棒の一部が穴にかかると、手首にかかるトルクや、手先のわずかな押し戻され方が変わる。そこに穴の方向の手がかりがある。"
        "手首の力・トルク、手先のずれ、それらの短い平均と長い平均、触れた瞬間の値を、2 層（各 96 個）のニューラルネットに入れ、穴までのずれを 0.02 秒ごとに推定する。"
        "渦巻きは続けたまま、その中心を推定した場所へ動かす。推定が外れても渦巻きが周りを探すので、大きく失敗しにくい。<br/>"
        "学習では、シミュレーターだけが知っている本当の穴の位置を正解に使った。まず渦巻きだけで動かしてデータを集め、次に学習した方策で動かしてデータを集め直す（DAgger）。"
        "動かすときに使うのは、力覚センサーと手先の位置だけである。センサーの値には、学習でも評価でも雑音を加えた。力 0.3 N、トルク 0.01 Nm の雑音を 2 ミリ秒ごとに入れ、10 回分を平均して使う。さらに、1 回の試行の間ずっと同じ 0 点のずれと、手先の位置の誤差 0.05 mm も加えた。")]
    s += [KeepTogether(fig("figures/g3_estimate.png", 128, f"図2　触れたあとの、穴の位置のずれ（重みの学習には使わず、版を選ぶのに使った 96 個の配置）。触れた直後に {E['camera']:.1f} mm から {E['touch'][0]:.1f} mm まで縮む。力覚を隠すと {E['touch_noft'][0]:.1f} mm"))]
    s += [p("4. 実験", H2), p(
        "次の 5 つを、同じ 200 個の配置で比べた。①固い位置制御：推定した場所へそのまま押し込む。②渦巻き（調整前）：最初に決めた間隔 1.5 mm、2 cm/s。③渦巻き（調整後）。"
        "④触覚の方策から力覚を隠して学習し直したもの。⑤触覚の方策（提案）。<br/>"
        "試験の配置は学習にも調整にも使わず、方策と比べ方を文書（docs/evaluation_protocol.md）で固定してから、<b>1 回だけ</b>評価した。"
        "主な比較は、カメラがずれた場合の⑤と③である。時間は、失敗を 30 秒と数えた 1 回あたりの所要時間で比べ、幅はブートストラップによる 95% 区間で示す。")]
    NM = {"stiff": "① 固い位置制御", "spiral": "② 渦巻き（調整前）", "spiral_tuned": "③ 渦巻き（調整後）", "touch_noft": "④ 触覚の方策（力覚なし）", "touch": "⑤ 触覚の方策（提案）"}
    rows = [["やり方", "ふつうのカメラ\n成功率", "カメラずれ\n成功率", "95% 信頼区間", "探す時間\n中央値 [s]", "最大接触力\n中央値 [N]"]]
    for c, n in NM.items():
        a, b = N["conds"][c], X["conds"][c]
        rows.append([n, pct(a["rate"]), pct(b["rate"]), f"{b['lo'] * 100:.1f}〜{b['hi'] * 100:.1f} %", "−" if c == "stiff" else f"{b['search_med']:.2f}", f"{b['force_med']:.0f}"])
    s += [p("5. 結果", H2), KeepTogether([table(rows, [52, 27, 24, 30, 22, 22]), p("表1　本番の試験の結果（各 200 回）。右の 3 列はカメラがずれた場合。探す時間は、縁に触れてから奥に入るまで（成功した回）", C)]), Spacer(1, 4)]
    s += fig("figures/g1_success.png", 150, "図3　成功率。縦の線は 95% 信頼区間")
    s += [KeepTogether(fig("figures/g2_time.png", 128, "図4　カメラがずれた場合に、縁に触れてから差し込みが終わるまでの時間"))]
    s += [p(f"<b>提案は、よく調整した渦巻きより速い。</b>カメラがずれた場合、1 回あたり平均 {-A['dtime']:.2f} 秒短かった（95% 区間 {-A['dtime_hi']:.2f}〜{-A['dtime_lo']:.2f} 秒）。"
            f"探す時間の中央値は {sp['search_med']:.1f} 秒から {tc['search_med']:.1f} 秒になった。成功率は {pct(tc['rate'])} と {pct(sp['rate'])} で、この差は偶然の範囲である（マクネマー検定 p = {A['p']:.2f}）。"
            "この時間差には、失敗を 30 秒と数えた分も含まれる。あとから両方が成功した 192 回だけで比べると、差は 0.57 秒（0.46〜0.65 秒）だった。"),
          p(f"<b>固い位置制御は、ずれに弱い。</b>ふつうのカメラでは {pct(N['conds']['stiff']['rate'])} 入るが、カメラがずれると {pct(st['rate'])} に落ち、最大接触力の中央値は {st['force_med']:.0f} N だった。提案では {tc['force_med']:.0f} N だった。"),
          p(f"<b>力覚だけの効果は、本番では確かめきれなかった。</b>力覚を隠した④との差は 1 回あたり {-Q['dtime']:.2f} 秒で、95% 区間（{-Q['dtime_hi']:.2f}〜{-Q['dtime_lo']:.2f} 秒）が 0 をまたいだ。"
            "④も、柔らかい腕がどれだけ押し戻されたかを手先の位置から読めるので、触れた情報をまったく使っていないわけではない。穴の位置を当てる精度では力覚があるほうが良かった（図2）が、これはセンサーの雑音の大きさによる。平均をとらず雑音が約 3 倍残る場合は、ほとんど差がなかった。"),
          p(f"<b>カメラが正しければ、差はない。</b>ふつうのカメラでは②〜⑤のどれも {pct(min(N['conds'][c]['rate'] for c in ('spiral', 'spiral_tuned', 'touch_noft', 'touch')))} 以上で入り、触覚の出番は少ない。")]
    s += [KeepTogether(fig("figures/g4_paths.png", 158, "図5　同じ配置で棒の先がたどった道（真上から）。＋が穴、×がカメラによる穴の推定。つかむ位置もずれているため、棒の先は × から離れたところで縁に触れる"))]
    s += [p("6. 試行錯誤", H2), p(
        "<b>つかんだ棒が傾いて引っかかった。</b>2 本の指が別々に動くと、棒が押されて横に流れ、傾いた。左右の指を連動させ、握る力を上げると、開発用の配置での成功率が 53% から 85% に上がった。"), p(
        "<b>動きを丸ごと強化学習させて失敗した。</b>進化戦略で探索の動きをすべて学習させると、成功は約半分で頭打ちになった。調べると、力覚をほとんど使わずに一直線に走り、穴を外すと台から落ちていた。"), p(
        "<b>「学習で速くなった」のほとんどは、比べる相手が弱いだけだった。</b>次に、渦巻きの中心だけを進化戦略で学習させると、渦巻きより速くなった。"
        "ところが渦巻きの間隔と速さを広い範囲で調整し直すと、その調整に使った配置では、学習なしでも成功 100%・平均 3.3 秒になり、学習した方策（98%・3.2 秒）に並んだ。開発用の 100 個の配置では、この方策は失敗が渦巻きより少なかった（0 回と 3 回）が、両方が成功した回の速さはほぼ同じだった。この方策は本番の試験の前に候補から外したので、本番の配置では評価していない。"), p(
        "<b>触れた感触を、直接「場所」に変えることにした。</b>進化戦略は力覚の手がかりを使い切れていなかった。正解を教える学習に変えると、触れた直後から穴の場所を当てられた。"
        "最初は雑音なしで 0.4 mm まで当たったが、本物のセンサーでは測れない小さな変化を読んでいると考え、雑音を加えてやり直した。自分の動きでデータを集め直すと、開発用の配置で、進化戦略の方策よりも平均 0.3 秒速くなった（両方が成功した回）。"), p(
        "<b>評価のコードにも間違いがあった。</b>固い位置制御が 100 回とも失敗したのを不自然に思って調べると、成功の判定が抜けていた。直すと 27% だった（開発用の配置）。試験の配置を使う前に見つけられた。")]
    s += [p("7. 工夫した点と、得られた知見", H2), p(
        "・目（画像）でだいたいの場所を、触覚で最後の数ミリを、と役割を分けた。<br/>"
        "・学習した方策だけに頼らず、渦巻きを土台に残した。推定が外れても探し続けられる。<br/>"
        "・学習しない方法も同じように手間をかけて調整し、いちばん強い相手と比べた。新しい方法の効果は、相手の調整しだいで大きく見えてしまう。<br/>"
        "・動きを直接学ばせるより、「穴はどこか」という中間の答えを学ばせるほうが、少ないデータで安定した。")]
    s += [p("8. 反省点と今後", H2), p(
        "最初から、学習しない方法を十分に調整して比べる相手にしていれば、遠回りは減らせた。評価のコードも、全部のやり方で「明らかに成功するはずの例」を先に試すべきだった。<br/>"
        "シミュレーションだけで、実機では試していない。棒と穴の形は 1 種類で、摩擦や穴のすき間を変えた試験もしていない。センサーの雑音は仮定した値である。"
        "④と⑤の学習は 1 系列ずつなので、学習の乱数による違いは調べていない。学習で加えたずれは、カメラずれと同じく棒と穴が同じ向きにずれるものを想定しており、違うずれ方では効果が変わりうる。"
        "今後は、形やすき間を変えた試験、力覚の効果の追加の検証、実機での確認に進みたい。")]
    s += [p("9. 使ったもの", H2), p(
        "MuJoCo、PyTorch（画像の CNN）、NumPy（触覚のネットワークと制御）、matplotlib、imageio、reportlab。ロボットのモデル、制御、学習、評価のコードはこの課題のために新しく作り、最終課題のサンプルのコードは使っていない。"
        "コードの作成には AI のコーディング支援ツールを使った。本文と表の本番の数値は、評価の結果ファイルから自動で入れている。")]
    doc.build(s)
    print(out)


if __name__ == "__main__":
    main()
