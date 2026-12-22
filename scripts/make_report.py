"""提出用レポート（PDF）を作る。

    ACCOUNT=<アカウント名> PYTHONPATH=. .venv/bin/python scripts/make_report.py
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
    S = json.load(open("results/summary.json"))
    T, X = S["test"], S["test_shift"]
    E0, E1 = S["test_est"], S["test_shift_est"]
    FA = S["failures"]["test_shift"]
    os.makedirs("report", exist_ok=True)
    out = f"report/PAI応用2最終課題_{acc}.pdf"
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm)
    s = []
    s += [p("AI で穴を見つけ、インピーダンス制御で差し込む<br/>すき間 0.5 mm のペグ・イン・ホール", H1), Spacer(1, 4)]

    s += [p("1. 課題の概要と目的", H2), p(
        "ロボットアームが、四角い棒（ペグ）を机の上のブロックの穴に差し込む作業をシミュレーションで実現した。"
        "棒は 2 cm 角で、穴とのすき間は片側 0.5 mm しかない。穴の位置は「だいたい」しか分からず、カタログ上の位置から最大 3 cm ずれる。"
        "そこで、真上のカメラ画像から CNN で穴の位置を推定し、第5回で学んだタスク空間のインピーダンス制御で、穴の縁に当たっても強い力をかけずに差し込む。"
        "目的は、AI による位置の推定、柔らかい制御、穴を探す動きが、それぞれどれだけ成功率と接触力に効くかを、同じ条件で 200 回ずつ比べて示すことである。")]

    s += [p("2. 環境", H2), p(
        "シミュレーターは MuJoCo を使った。アームは講義の題材に合わせて 6 関節のモデルを自作した。根元の旋回、肩・ひじ・手首の曲げ、手首のひねりと曲げの順に並び、"
        "各関節はトルクで動かす。先端には長さ 10 cm の棒を固定した。穴は 4 枚の壁で囲み、深さは 4 cm とした。"
        "棒の先端が穴の上面から 30 mm 入れば成功とし、15 秒で打ち切る。穴の位置、ブロックと机の色、照明の向きは試行ごとに乱数で変えた。")]

    s += [p("3. 方法", H2), p("<b>3.1 タスク空間のインピーダンス制御</b>"), p(
        "棒の先端に、目標の位置と姿勢へ向かうばねとダンパーが付いているようにふるまわせる。"
        "先端のヤコビ行列を J、関節空間の慣性行列を M(q) として、タスク空間の慣性行列 Λ = (J M⁻¹ J^T)⁻¹ を毎ステップ計算し、"
        "τ = J^T Λ [K(x_d − x) − D v] + h + τ_null を出す。v は先端の速度、h は重力・コリオリ力・遠心力の項で、第4回の動力学で学んだ形である。"
        "K は加速度の次元のゲイン [1/s²] で、実際のばねの強さは Λ K になる。差し込む姿勢では Λ の位置成分が約 3.5〜7.6 kg なので、"
        "インピーダンス制御（K は横 1200、縦 300）のばねは、横で約 4〜9 kN/m、縦で約 1 kN/m である。"
        "比較のため、同じ式で K を 3000 に上げた「固い位置制御」も用意した。ばねは約 10〜23 kN/m になる。"
        "D は臨界減衰になるように K から決め、余った自由度はヌル空間で楽な姿勢に寄せる。"),
        p("<b>3.2 押しつけと渦巻き状の探索</b>"), p(
        "インピーダンス制御では、ばねの目標を先端の 2 cm 下に置き、約 20 N の力で押しつける（縦のばね約 1 kN/m × 2 cm）。"
        "穴の縁に当たって 0.3 秒以上止まったら、推定位置を中心に、間隔 1.5 mm のアルキメデスの渦巻きを毎秒 2 cm の速さでなぞる。"
        "先端が 4 mm 沈んだら穴に入ったとみなし、横の目標をその場に固定して押し込む。横が柔らかいので、棒は穴の壁にならって中心へ寄る。"),
        p("<b>3.3 AI による穴の位置の推定</b>"), p(
        "真上のカメラの 128×128 画像から、穴の中心 (x, y) を回帰する CNN を作った。3×3 の畳み込み 2 層とプーリングを 4 段重ね、全結合 2 層で出力する。"
        "学習データはシミュレーターで描いた 3000 枚で、穴の位置・色・照明の向きを毎回変えた。明るさとコントラストもランダムに変えて学習した。"
        f"学習は 25 エポックで、Mac の GPU で数分かかった。別に描いた 200 枚の試験画像での誤差は、平均 {E0['mean']:.2f} mm、95% 点 {E0['p95']:.2f} mm だった。")]
    s += fig("figures/fig6_vision.png", 150, "図1　真上のカメラ画像と、CNN の推定（緑）および本当の穴の中心（白）")

    s += [p("4. 実験", H2), p(
        "同じ 200 個の穴の配置で、次の 7 つを比べた。A：カタログ上の位置＋固い制御。B：カタログ上の位置＋インピーダンス制御と探索。"
        "C：AI の推定＋固い制御。D：AI の推定＋インピーダンス制御と探索（提案）。E：本当の位置＋インピーダンス制御と探索（上限の参考）。"
        "さらに、D の成功が柔らかさと探索のどちらによるかを分けるため、F：AI＋固い制御＋探索、G：AI＋インピーダンス制御で探索なし、も加えた。"
        "加えて、実際のロボットでよく起きる「カメラの取り付けのずれ」を想定し、カメラを最大 3 mm 動かし、最大 0.4° 傾けた画像も 200 枚作った。"
        "この画像は学習に使っていない。成功率の幅は、ウィルソンの方法による 95% 信頼区間で示す。"
        "接触力は、10 ms のローパスをかけた値の最大と、打ち切り前 1 秒の平均（押しつけ続けている力）の 2 つを記録した。")]

    def rows(R, conds):
        out = [["やり方", "成功率", "95% 信頼区間", "成功までの\n時間 中央値 [s]", "最大接触力\n中央値 [N]", "最後の1秒の力\n中央値 [N]"]]
        for c in conds:
            r = R[c]
            out.append([c[0] + "　" + SHORT[c], pct(r["rate"]), f"{r['lo'] * 100:.1f}〜{r['hi'] * 100:.1f} %",
                        f"{r['time_med']:.1f}" if r["time_med"] else "−", f"{r['max_force_med']:.0f}", f"{r['end_force_med']:.0f}"])
        return out
    SHORT = {"A_nominal_stiff": "カタログ位置＋固い制御", "B_nominal_impedance": "カタログ位置＋インピーダンス＋探索",
             "C_vision_stiff": "AI＋固い制御", "F_vision_stiff_search": "AI＋固い制御＋探索",
             "G_vision_impedance_nosearch": "AI＋インピーダンス（探索なし）", "D_vision_impedance": "AI＋インピーダンス＋探索（提案）",
             "E_true_impedance": "本当の位置＋インピーダンス＋探索"}
    ALL = ["A_nominal_stiff", "B_nominal_impedance", "C_vision_stiff", "F_vision_stiff_search",
           "G_vision_impedance_nosearch", "D_vision_impedance", "E_true_impedance"]
    W = [62, 16, 27, 23, 23, 23]
    s += [PageBreak(), p("5. 結果", H2), KeepTogether([table(rows(T, ALL), W),
          p("表1　ふつうのカメラでの結果（各 200 回）", C)]), Spacer(1, 6),
          KeepTogether([table(rows(X, ALL), W),
          p(f"表2　カメラの取り付けがずれた場合（各 200 回）。AI の推定のずれは平均 {E1['mean']:.2f} mm、最大 {E1['max']:.2f} mm", C)]), Spacer(1, 4)]
    s += fig("figures/fig1_success.png", 160, "図2　やり方ごとの成功率")
    s.append(PageBreak())
    s += fig("figures/fig2_force.png", 150, "図3　差し込み中の最大接触力（対数目盛）。0 N は、縁に当たらずにそのまま入った場合")
    s += fig("figures/fig3_error_time.png", 150, "図4　カメラがずれた場合の、AI の推定のずれと成功までの時間（D）")
    s += fig("figures/fig4_stiff_fail.png", 120, "図5　固い制御は穴の縁に当たると、強く押した棒が傾いて倒れる")
    s += fig("figures/fig5_search.png", 120, "図6　インピーダンス制御は、軽く押しつけながら渦巻き状に穴を探す")

    c, d, f, g = X["C_vision_stiff"], X["D_vision_impedance"], X["F_vision_stiff_search"], X["G_vision_impedance_nosearch"]
    s += [p("6. 考察", H2), p(
        f"<b>AI がないと、穴の場所が分からない。</b>カタログ上の位置のままだと、ずれは中央値 {T['A_nominal_stiff']['err_med']:.1f} mm になり、"
        f"すき間 0.5 mm の穴にはほぼ入らない（A {pct(T['A_nominal_stiff']['rate'])}、B {pct(T['B_nominal_impedance']['rate'])}）。"
        "間隔 1.5 mm の渦巻きで 3 cm 四方を探すには、15 秒では足りなかった。"), p(
        f"<b>AI が正確なときは、制御の違いは小さい。</b>ふつうのカメラでは推定のずれが平均 {E0['mean']:.2f} mm で、すき間とほぼ同じである。"
        f"そのため固い制御でも {pct(T['C_vision_stiff']['rate'])} が入った（表1 C）。探索のないインピーダンス制御（G）は {pct(T['G_vision_impedance_nosearch']['rate'])} で、"
        "ずれがすき間を少し超えた試行は、柔らかさだけでは入らなかった。"), p(
        f"<b>推定がすき間より大きくずれると、違いがはっきり出る。</b>カメラのずれで推定が平均 {E1['mean']:.1f} mm ずれると、"
        f"固い制御（C）は縁に当たり、最大接触力の中央値は {c['max_force_med']:.0f} N、最後の 1 秒も {c['end_force_med']:.0f} N で押し続けた。"
        f"記録を見ると、強い力で押した棒が大きく傾いて倒れていた（失敗した試行の棒の傾きの中央値は約 175°）。成功率は {pct(c['rate'])} である。"
        "実機なら部品や棒を壊しかねない。"), p(
        f"<b>柔らかさと探索は、両方そろって効く。</b>固い制御に探索だけを足しても（F）{pct(f['rate'])}、"
        f"インピーダンス制御だけで探索しなくても（G）{pct(g['rate'])} にとどまった。両方を組み合わせた D は {pct(d['rate'])} が入り、"
        f"最大接触力の中央値は {d['max_force_med']:.0f} N に収まった。固い制御は、縁に当たった時点で大きな力が出て棒が傾くため、探索の動きをしても穴に落ちない。"
        "柔らかい制御だけでは、穴の上にいないと入らない。柔らかく当てて、そのまま横に探すことで、AI の数ミリのずれを埋められる。"), p(
        f"<b>失敗した {FA['n_fail']} 回を、打ち切りを 60 秒に延ばしてやり直した。</b>{FA['n_success_if_60s']} 回は入り、"
        "そのうち多くは 15.0〜15.3 秒で入った。つまり、ほとんどは打ち切りぎりぎりの時間切れだった。"
        "これらの試行では、渦巻きは推定のずれより外側（約 10 mm）まで回っていた。穴の上を一度通っても落ちきれず、外側の周回で入ったとみられる。"
        "渦巻きの間隔 1.5 mm が、棒が穴に落ちる範囲（中心から 0.5 mm 程度）より広いためと考えられる。"
        f"残る {FA['n_fail'] - FA['n_success_if_60s']} 回は 60 秒でも入らなかった。")]

    s += [p("7. 工夫した点", H2), p(
        "・第4回の動力学（慣性行列、重力・コリオリの項）と第5回の制御（インピーダンス制御、減衰比）を、そのまま一つの制御則として実装した。<br/>"
        "・AI の有無、固い制御と柔らかい制御、探索の有無を、同じ 200 個の配置で比べ、どの要素が効いているかを分けた。<br/>"
        "・AI が正確すぎると制御の違いが見えないため、学習に使っていない「カメラのずれ」の条件を加え、AI が外れたときに何が起きるかを確かめた。<br/>"
        "・接触力は、最大値と押し続けている力の 2 つで測り、衝突の一瞬のとがりだけに結果が左右されないようにした。<br/>"
        "・失敗した試行は、打ち切り時間を延ばしてやり直し、原因を数字で確かめた。表や本文の数字は、評価の結果ファイルから自動で入れている。")]

    s += [p("8. 限界と今後", H2), p(
        "シミュレーションだけで、実機では試していない。穴に面取りがなく、棒の姿勢の誤差も入れていない。棒は手先に固定しており、つかむ動作はない。"
        "今後は、①渦巻きの間隔を狭める、または接触力の向きから穴の方向を推定して探索を短くする（間隔を変えた場合は、新しい試験の配置で評価し直す）、"
        "②強化学習で、探索の動きと剛性の切り替えを学ばせる、③棒をつかむ動作から始める、の順に進めたい。")]

    s += [p("9. 使ったもの", H2), p(
        "MuJoCo（物理シミュレーター）、PyTorch（CNN の学習）、NumPy、imageio、matplotlib、reportlab。ロボットのモデル、制御、探索、学習と評価のコードは、"
        "この課題のために新しく作った。最終課題のサンプルのコードは使っていない。開発には AI のコーディング支援ツールを使った。"
        "結果の数値は、すべて付属のスクリプトで再現できる。", B)]
    doc.build(s)
    print(out)


if __name__ == "__main__":
    main()
