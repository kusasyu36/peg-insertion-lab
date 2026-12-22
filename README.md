# AI で穴を見つけ、インピーダンス制御で差し込むペグ・イン・ホール

6 関節のアームが、2 cm 角の棒を、すき間が片側 0.5 mm しかない穴に差し込む MuJoCo シミュレーションです。

- **AI**：真上のカメラ画像から、CNN が穴の中心を推定する（平均誤差 0.29 mm）
- **制御**：タスク空間のインピーダンス制御。穴の縁に当たったら、軽く押しつけながら渦巻き状に探す

## 結果（各 200 回）

<!-- RESULTS -->
| やり方 | ふつうのカメラ | カメラがずれたとき |
|---|---|---|
| カタログ位置 ＋ 固い位置制御 | 0 %（最大接触力 423 N） | 0 %（最大接触力 425 N） |
| カタログ位置 ＋ インピーダンス制御 | 4 %（最大接触力 29 N） | 4 %（最大接触力 29 N） |
| AI ＋ 固い位置制御 | 96.5 %（最大接触力 0 N） | 4 %（最大接触力 960 N） |
| AI ＋ インピーダンス制御＋探索（提案） | 100 %（最大接触力 8 N） | 94.5 %（最大接触力 31 N） |
| 本当の位置 ＋ インピーダンス制御（上限の参考） | 100 %（最大接触力 8 N） | 100 %（最大接触力 8 N） |
| AI ＋ 固い位置制御＋探索 | 99.5 %（最大接触力 57 N） | 9.5 %（最大接触力 234 N） |
| AI ＋ インピーダンス制御、探索なし | 87 %（最大接触力 8 N） | 2 %（最大接触力 23 N） |
<!-- /RESULTS -->

最大接触力は中央値です。カメラのずれは、最大 3 mm の位置ずれと 0.4° の傾きです。この画像は学習に使っていません。

## 構成

```
peglab/scene.py     シーン（自作 6 関節アーム、棒、穴あきブロック、カメラ）
peglab/control.py   タスク空間のインピーダンス制御
peglab/episode.py   1 回の差し込み（移動 → 下ろす → 渦巻き探索 → 押し込み）
peglab/vision.py    穴の位置を当てる CNN
scripts/            データ作成・学習・評価・動画・図・レポート
models/holenet.pt   学習済みの CNN
results/            200 回ずつの評価結果
```

## 動かし方

`zsh scripts/run_all.sh` で、画像づくりから数字のまとめまでを続けて行えます。1つずつ動かす場合は次のとおりです。

```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=.
.venv/bin/python scripts/render_dataset.py   # 学習・試験・カメラずれ試験の画像（画面の描画が必要）
.venv/bin/python scripts/train_vision.py     # CNN の学習
TEST=test .venv/bin/python scripts/evaluate.py           # ふつうのカメラで 7 つのやり方を比較
TEST=test_shift .venv/bin/python scripts/evaluate.py     # カメラがずれた場合（7 つのやり方）
.venv/bin/python scripts/analyze_failures.py  # 提案手法の失敗の原因を調べる
.venv/bin/python scripts/summarize.py        # 数字をまとめる（README の表も更新）
.venv/bin/python scripts/make_video.py       # 動画
.venv/bin/python scripts/make_figures.py     # 図
.venv/bin/python scripts/make_report.py      # レポート
```

macOS（Apple Silicon）、Python 3.11、MuJoCo 4.2 で確かめました。

## ライセンス

MIT
