# 見て、つかんで、触って差し込む

6 関節のアームが、2 cm 角の棒をつかみ、すき間が片側 0.5 mm しかない穴に差し込んで手を離す MuJoCo シミュレーションです。

- **目**：真上のカメラ画像から、CNN が穴の位置と、棒の位置・向きを推定する
- **腕**：タスク空間のインピーダンス制御。穴の縁に触れたら、軽く押しつけながら渦巻き状に探す
- **触覚**：手首の力・トルクと手先のずれの履歴から、小さなニューラルネットが穴の場所を当て、渦巻きの中心をそこへ動かす

## 結果（試験の配置で各 200 回、1 回だけ評価）

| やり方 | ふつうのカメラ | カメラがずれたとき | 探す時間（ずれたとき、中央値） |
|---|---|---|---|
| 固い位置制御 | 75.5 % | 22.5 % | − |
| 渦巻き探索（調整前） | 98.5 % | 82.5 % | 10.72 秒 |
| 渦巻き探索（調整後） | 99.5 % | 97.0 % | 1.78 秒 |
| 触覚の方策（力覚を隠して学習） | 98.0 % | 98.0 % | 1.15 秒 |
| **触覚の方策（提案）** | 99.5 % | 99.0 % | 1.08 秒 |

- カメラのずれは、最大 3 mm の位置ずれと 0.4° の傾きです。学習には使っていません。
- 提案は、よく調整した渦巻きより 1 回あたり平均 0.95 秒速くなりました（95% 区間 0.44〜1.50 秒、失敗は 30 秒と数えた）。両方が成功した 192 回だけで比べると 0.57 秒です。成功率の差は偶然の範囲です。
- 力覚を隠した場合との差は 0.33 秒で、95% 区間が 0 をまたぎました。力覚だけの効果は、この試験では確かめきれていません。
- 評価の決まりは [docs/evaluation_protocol.md](docs/evaluation_protocol.md) に、試験の前に書きました。

## 構成

```
peglab/scene_grasp.py   シーン（自作 6 関節アーム、グリッパー、棒、穴、カメラ、力覚センサー）
peglab/grasp.py         1 回の動き（つかむ → 運ぶ → 探す → 差し込む → 離す）とインピーダンス制御
peglab/vision_grasp.py  穴と棒の場所を当てる CNN
peglab/touch.py         触れた感触から穴の場所を当てるネットワークと、それを使う方策
scripts/                データ作成・学習・評価・図・動画・レポート
models/                 学習済みの重み（scenenet.pt、touch.npz、touch_noft.npz）
results/                評価の結果
```

`scene.py`、`episode.py`、`vision.py` と、それを使う `evaluate.py` などは、棒を手先に固定した最初の版です。
最初の版の説明では「柔らかさと探索の両方が必要」としていましたが、押しつける力がそろっていない比較だったため、取り下げます。

## 動かし方

```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=.
zsh scripts/grasp_pipeline.sh                  # 画像づくりと CNN の学習（画面の描画が必要）
.venv/bin/python scripts/tune_spiral.py        # 渦巻きの調整（任意）
.venv/bin/python scripts/collect_touch.py      # 触覚のネットワークの学習（8 コアで約 40 分）
.venv/bin/python scripts/tune_touch.py         # 版と動かす速さの選択
TEST=g_test .venv/bin/python scripts/grasp_eval.py
TEST=g_test_shift .venv/bin/python scripts/grasp_eval.py
.venv/bin/python scripts/grasp_summarize.py    # 集計
zsh scripts/grasp_finish.sh                    # 図・動画・レポート（画面の描画が必要）
```

`tune_touch.py` のあと、選んだ版を `models/touch.npz` と `models/touch_noft.npz` にコピーします（今回は `touch_r2` と `touch_noft_r3`）。
macOS（Apple Silicon）、Python 3.11、MuJoCo 4.2 で確かめました。

`train_rl.py` と `train_residual.py` は、採用しなかった進化戦略の試みです。

## ライセンス

MIT
