# 材料組成探索と造形プロセスの多目的最適化

実測データの有限候補を使い、**材料の組成を選ぶ問題**と、**同じ材料の製造条件を選ぶ問題**を比較した。どちらも候補入力を最初に公開し、選んだ候補の測定値だけを順次公開する。

| ケース | 選ぶ条件 | 評価する値 | 比較手法 |
| --- | --- | --- | --- |
| 超電導材料の組成探索 | Y・Ba・Cu・Oの4元素のみを含む182組成。原子数を原子比に変換する | 臨界温度の平均値を最大化 | ランダム、BoTorchのEI、robotorchanのEI・UCB・Thompson sampling |
| Ti-6Al-4Vのレーザー粉末床溶融結合 | レーザー出力と走査速度。42条件のうち両目的値が揃う35条件 | 引張強さを最大化し、XCTで測った平均表面粗さを最小化 | ランダム、ランダム重み付きEI、robotorchanとBoTorchのqLogEHVI |

## 材料開発の事例

UCIの組成表から、Y・Ba・Cu・Oがすべて正で、それ以外の元素を含まない720行を抽出した。各行の4元素の原子数を合計で割り、小数第8位まで丸めた。原子比が同じ行の臨界温度は平均し、182組成を得た。各列の入力のみを使って0〜1にスケーリングした。候補一覧での最良値は100.1 K。

この設定で選べるのは原子比で、熱処理、雰囲気、酸素量の実測誤差、結晶相、測定方法の差はモデル化しない。同一組成の報告値を平均しているため、実験室間のばらつきや、特定の合成条件で達成できる臨界温度は別途確認が必要になる。

- **EI**は現在の最良観測を更新する期待量で候補を順位付けする。
- **UCB**は事後平均に不確かさの項を加える。今回は探索係数を `beta=2` に固定した。
- **Thompson sampling**は未評価の全候補上で事後関数を1回同時サンプリングし、そのサンプル上の最大点を選ぶ。候補ごとに独立した乱数を足す方法とは区別する。

## プロセス最適化の事例

Ti-6Al-4Vの公表Excel表から、レーザー出力と走査速度、および引張強さと平均表面粗さを読み込む。断面の粗さ、気孔率、微細組織、変形特性などの列も配布されているが、今回のモデル入力は2つの加工条件とした。表面粗さまたは引張強さの欠損を含む7条件は候補一覧から除き、欠損を推定値で補わない。

引張強さと表面粗さの最良点は異なり、カタログのパレート集合には6条件がある。ハイパーボリューム計算では参照点を800 MPa・20 µmとし、引張強さの改善を400 MPa、表面粗さの減少を20 µmで割って、両出力を最大化方向に揃える。固定した参照点と尺度は全手法共通。参照点と尺度を変えると、ハイパーボリュームの値やスカラー化の優先度は変わりうる。

- **ランダム重み付きEI**は各反復で一様乱数の重みを引き、観測済み2目的の重み付き和で単一GPを学習する。そのスカラー目的のEIで次の候補を決める。
- **qLogEHVI**は目的ごとに独立なGPを学習し、観測済みのパレートフロントのハイパーボリューム改善量を使う。今回は `q=1`、Sobol QMCサンプル数32とし、公開BoTorch獲得関数の同じ設定を使う。
- 元の性能表は各設定での集計値。両目的が揃った条件は、どちらかの計測が欠けた条件とは収録傾向が異なる可能性がある。最適化の優劣は今回の35候補内で評価した。実ラインへの移行では材料ロット、装置の状態、試験方法、再現性の確認が必要になる。

## 実験手順

各事例25シード、各シードで共通の初期6候補と追加10候補を使う。1候補の評価で、その事例の目的値をすべて観測する。モデルは現在までに観測した入力と出力で再学習し、未測定候補から次の1点を選ぶ。BoTorchとrobotorchanの比較では学習入口を替え、Exact GPの設定と獲得関数は揃える。

超電導ではカタログ内最良臨界温度との差、チタンでは全カタログのハイパーボリュームと、その時点までに観測した条件によるハイパーボリュームとの差を評価する。どちらも小さいほど良い。チタンではカタログ全体のパレート条件を何点見つけたかも集計する。最終差は同じシードを組にし、対応付きブートストラップ10,000回の95%区間を記録する。

## 実測結果

2事例の225試行がすべて完走した。予備実行18件の候補・測定履歴が本評価と一致した。
モデル設定を揃えたBoTorchとrobotorchanは、各事例25シードすべてで同じ候補履歴を生成した。

| 16評価での指標 | ランダム | robotorchan EI | UCB | Thompson sampling |
| --- | ---: | ---: | ---: | ---: |
| 超電導の最良臨界温度との差の平均（K） | 4.589 | 3.312 | 3.860 | 3.112 |
| カタログ内最良組成を観測したシード数 | 4/25 | 2/25 | 2/25 | 2/25 |

EIとThompson samplingは、ランダムに対して平均の最良値との差をそれぞれ1.277 Kと
1.477 K縮めた。対応差の95%区間はそれぞれ −2.197〜−0.381 K、−2.438〜−0.451 K。
Thompson samplingとEIの直接比較、およびUCBとランダムの比較では95%区間がゼロを含んだ。
最良組成そのものを見つけた回数も集計しており、ランダムの方が多かった。

| 16評価での指標 | ランダム | ランダム重み付きEI | robotorchan qLogEHVI |
| --- | ---: | ---: | ---: |
| チタン合金の正規化ハイパーボリューム差の平均 | 0.02642 | 0.01226 | 0.01090 |
| カタログのパレート6条件を観測した平均件数 | 2.48 | 4.24 | 4.28 |

qLogEHVIはランダムよりハイパーボリューム差を平均0.01552縮めた
（対応差の95%区間 −0.02329〜−0.00815）。ランダム重み付きEIもランダムより差を縮めた。
qLogEHVIと重み付きEIの直接比較は95%区間がゼロを含んだ。

![材料の最良値との差、プロセスのハイパーボリューム差、代表シードの評価点](learning-curves.png)

左と中央の線は中央値、帯は25〜75パーセンタイル。右は最初のシードで実際に観測した条件を、
全カタログの引張強さと表面粗さに重ねた例。定量比較には全25シードを使用した。

## 再現と出典

[固定CPU環境](../../../README.md#reproduce-the-smoke-run)を用いる。元ファイルは必要に応じて配布元から取得し、両ファイルともSHA-256で照合する。

```sh
python -m pip install --no-deps --require-hashes \
  -r benchmarks/cross_library/requirements/requirements-materials.lock
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cross_library.case_studies.materials_comparison \
  --data-dir results/case-studies-materials-data --output results/case-studies-materials
python -m benchmarks.cross_library.case_studies.materials_comparison_report \
  results/case-studies-materials results/case-studies-materials-report --data-dir results/case-studies-materials-data
```

- [マニフェスト](manifest.json)、[超電導の試行ログ](supercon.jsonl)、[チタン合金の試行ログ](titanium.jsonl)
- [最終評価](summary.csv)、[対応付き差分](paired.csv)、[予算別の推移](curves.csv)
- Hamidieh, K. (2018). *Superconductivty Data*. UCI Machine Learning Repository.
  [DOI 10.24432/C53P47](https://doi.org/10.24432/C53P47)
- Luo, Q., Lu, Y., Simpson, T. W., and Beese, A. M. (2022). *Processing, microstructure,
  mechanical property dataset for laser powder bed fusion additively manufactured Ti-6Al-4V*.
  [Zenodo 6587905](https://doi.org/10.5281/zenodo.6587905)
- 両データは原著者に帰属し、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)で公開されている。試行ログは加工済み候補IDと元行を保存する。UCIの行番号はヘッダーを除く1始まり。チタンの行番号はExcelシート上の1始まり。
