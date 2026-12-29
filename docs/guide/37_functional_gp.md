# 37. 関数データのGP・BO・AL実装ガイド

[理論と仮定](../theory/37_functional_gp.md) ・ [可視化](visualization.md) ・ [ガイド一覧](README.md)

## 最初に決めること

例えば電力を変えて振動スペクトルを測る場合、設定値が入力、スペクトルが応答です。
スペクトルから最終品質を予測する場合は同じスペクトルが入力に移ります。
まず新しい実験で何を指定し、何を測るかを決めます。

| 問い | 公開ビルダー | 設定名 | 候補の表現 |
|---|---|---|---|
| この焼成履歴で品質はどうなるか | `make_functional_input_gp` | `FunctionalInputGP` | 波形または係数と通常の設定値 |
| この配合でどんなスペクトルになるか | `make_functional_output_gp` | `FunctionalOutputGP` | 配合条件 |
| ヒーターの指令波形を変えると温度はどう変わるか | `make_function_to_function_gp` | `FunctionToFunctionGP` | 指令波形と通常の設定値 |

ビルダーは `robotorchan.functional` から読み込みます。設定名は `create_model` と `build_component` で使用できます。
モデルを生成した後に `fit()` を呼びます。戻り値をモデルに再代入せず、学習したインスタンスに対して予測します。

## 1. 配合から応答を学習する

リポジトリ直下で `python -m pip install -e ".[examples]"` を実行すると、Notebook用の依存関係も導入できます。
実験を行ごとに並べ、最後の軸に測定値を置きます。

[Notebook 106](../../examples/notebooks/106_functional_output.ipynb) では配合を1列、周波数を17点としてモデルを比較します。
[出力モデルの実装](../../src/robotorchan/functional/outputs.py) では、基底を渡すと訓練応答を係数に圧縮してから学習します。
予測のときは学習済みの変換を固定し、係数の事後分布を元の測定格子に戻します。
このため候補が2つなら平均も分散も [2,17] となり、サンプルを3本取ると [3,2,17] です。
学習時と異なる格子に同じ係数を無条件で展開することはできません。

`FunctionalData` は単一チャネルの [n,m] を内部で [n,m,1] に揃えます。
多チャネルの [n,m,c] を渡したときは出力ビルダーの `channel` で予測する系列を選びます。
通常の共変量と関数入力を併用するときは、学習時と同じ列順で `pack_functional_inputs` を使います。
係数入力では変換に使った基底の `gram` も渡します。

測定位置が揃わない場合は `basis` を省略し、格子ごとに作成した `FunctionalData` のリストを設計行と同順に渡します。
共通格子で一部だけ測定した場合は `mask=True` が観測済みです。選択チャネルが全欠測の行は学習から外します。
座標モデルの `posterior` は設定と座標を連結した行を受け取るので、曲線としては `coordinate_posterior(model, query, t)` で問い合わせます。

## 2. 候補を出して実験結果を戻す

損失の符号は `CurveObjective` が変換するため、呼び出し側で再度反転するのは誤差を表示するときだけです。

[Notebook 108](../../examples/notebooks/108_functional_target_bo.ipynb) では既知の最良値と、雑音を含む基準点集合の扱いを比較します。
[改善量の実装](../../src/robotorchan/optim/functional.py) は学習時の元の入力・応答を保持したモデルを受け取り、完全な曲線から基準効用を計算します。
対数期待改善では元の訓練曲線に対する効用の最大値を、雑音ありの対数期待改善では元の設計点を基準にします。
座標GPの訓練行は設計点と測定位置の組です。Notebook 後半では格子を固定するローカルな変換を介して、BoTorch の qLogNEI に重複しない設計点を渡します。
この変換は完全な潜在曲線を返す用途に限るため、部分出力や観測ノイズ付き予測を要求すると例外になります。

獲得関数の値と実測した効用は区別します。候補を実際に評価して得た波形を訓練応答に追記し、対応する設定を訓練入力に追記してから再学習します。
新しいデータで基底も更新するなら過去の全波形を同じ基底で再変換します。異なる基底の係数を直接連結してはいけません。

| 目的 | 使用する経路 | 注意点 |
|---|---|---|
| 曲線目標の改善 | `make_curve_improvement` / `CurveImprovement` | 完全な訓練曲線を持つモデル用。雑音ありは `noisy=True` |
| 実行可能な入力波形 | `optimize_profile_acqf` | `result.candidates` は復元済み。制御点は `result.metadata["coefficients"]` |
| 予測精度の向上 | `qFunctionalVariance` | 参照点の有無で全域と局所を切り替える。部分観測は参照点を指定 |
| 最終決定の改善 | `CurveKnowledgeGradient` | 高忠実度の決定集合と観測候補を分け、候補は q=1 |
| 曲線形状と消費量の両立 | `CurveMultiObjective` と BoTorch の qLogNEHVI | 効用は最大化方向。実現可能な点で Pareto 前線を評価 |

## 3. 設定と履歴を再利用する

同じ入力を明示的に参照させると、設定と測定データの寿命を分けられます。

[設定の実装](../../src/robotorchan/configuration.py) で version 1 の kind を model、type を FunctionalOutputGP とする場合、
params の train_X は設定値のテンソル、outputs は曲線データ、basis は任意の固定基底を参照します。
例えば `{"$ref": "measured"}` は呼び出し側の references の measured に対応します。
`configuration_schema` で設定項目を確認し、`build_component` で参照を解決すると未学習のモデルを取得できます。
[Notebook 113](../../examples/notebooks/113_functional_workflow.ipynb) の functional_study では、探索範囲をネストした設定にし、目標と固定基底を参照で渡します。

`robotorchan.discovery.describe_component` は別名と能力を返します。設定から生成できても任意の獲得関数と組み合わせられるとは限りません。
`check_workflow_config` の `conditional` は、格子・基底・事後分布の形状など実行時に確認する条件があることを示します。

`robotorchan.workflow.functional.FunctionalStudy` は連続変数、CPU倍精度、共通格子、固定基底、単一チャネル、逐次1点の目標照合を扱います。
初期候補を Sobol 列から選び、以降は対数期待改善を使います。観測ごとの既知分散を指定するケースや部分観測には座標モデルを直接使います。
`ask()` の後は `tell(trial, curve)` で完全な1曲線を返します。費用と制約残差は記録専用です。
`save` は新規ディレクトリに記述情報とテンソルを分けて保存します。履歴だけでなく学習済みの状態を残すには保存直前に `fit()` を呼びます。
`load` は整合性を確認しますが、保存者を認証しません。信頼できる保存元を使ってください。

## 4. Notebookを選ぶ

各冊は独立して実行できます。リポジトリ直下で例えば `python examples/run_notebooks.py --only 108_functional_target_bo.ipynb` を実行します。

- [104. 関数データの格子・基底・距離](../../examples/notebooks/104_functional_data.ipynb)
- [105. 焼成温度の履歴から品質を予測する](../../examples/notebooks/105_functional_input.ipynb)
- [106. スペクトル予測と不確実性](../../examples/notebooks/106_functional_output.ipynb)
- [107. 入力波形から応答波形への写像](../../examples/notebooks/107_functional_paired.ipynb)
- [108. 目標曲線に近づけるベイズ最適化](../../examples/notebooks/108_functional_target_bo.ipynb)
- [109. 実行可能な焼成プロファイルを設計する](../../examples/notebooks/109_functional_profile_bo.ipynb)
- [110. 曲線全体と部分観測の能動学習](../../examples/notebooks/110_functional_active_learning.ipynb)
- [111. 熱応答の多目的最適化と確率制約](../../examples/notebooks/111_functional_risk.ipynb)
- [112. 忠実度・観測費用と大規模な曲線予測](../../examples/notebooks/112_functional_fidelity.ipynb)
- [113. Factory・Studyと実験の再開](../../examples/notebooks/113_functional_workflow.ipynb)

## 5. 実験を拡大する前に

[合成データの比較結果](../../benchmarks/functional/results.json) には各シードの測定値があります。
`python benchmarks/functional/report.py benchmarks/functional/results.json --nodes 33 --output comparison.png` で図を生成できます。
低ランク近似の誤差、計算時間、区間の被覆率は別々に評価します。線形応答では線形回帰が最良で、低忠実度の利用で細かい格子の誤差が増えた条件もあります。

[スケーリング結果](../../benchmarks/functional/scaling-results.json) の厳密座標モデルでは、密な共分散行列の事前検査で2条件が停止しています。
平均と分散の表示には `iter_curve_marginals` を使えます。候補間の相関を必要とする意思決定には、同時事後分布を保つ基底圧縮などを優先します。
大規模な変分例は `python examples/functional_scaling.py variational --positive-noise` でノイズ分散を正に保ちます。この設定はサンプルコードで明示的に有効にするものです。
