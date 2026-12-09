# 時系列分類の実装ガイド

[理論](../theory/temporal_classification.md)・[Notebook 80](../../examples/notebooks/80_temporal_classification.ipynb) と対応する。コードを実行しながら確認する場合は Notebook を使用する。学習済み分類モデルの fit、predict_proba、sample_class_probabilities を再利用し、新たな必須モデルラッパーは導入しない。

## 1. モデル選択とデータ設計

| 問題 | モデル・予測方式 | 注意点 |
| --- | --- | --- |
| 設備の正常／異常 | Binary GP + classification_forecast | 異常の定義とラベル取得遅延 |
| 故障モードの種類 | Multiclass GP | クラス番号の大小に意味を持たせない |
| 劣化段階 | Ordinal GP | 順序閾値と順位損失 |
| 複数設備・ライン | MultiTask GP + multitask_classification_forecast | タスクと時間を混同しない |
| 前状態に依存する遷移 | 一段階分類GP + recursive_classification_forecast | ラグと外生変数の学習・推論時の整合 |
| 未確定の環境経路 | scenario_classification_forecast | シナリオの重み・経路依存 |
| 予測確率の変化 | rolling_temperature_calibration | 未来ラベルを校正に使用しない |
| ドリフト | prequential_classification | 再学習コストと少数クラス |

時刻、入力特徴量、ラベル、利用可能時刻を区別して保持する。ラベルはゼロ始まりのクラス番号。学習モデルに欠損ラベルを直接渡さず、利用可能な行だけを選択する。Rolling-origin の評価では NaN により履歴の観測ステップを保持する。時間を含む連続特徴量は学習時の変換を未来にも適用する。将来の環境値が未確定なら既知の入力として扱わない。

## 2. APIの配置

| API | 実装モジュール | 責務 |
| --- | --- | --- |
| ClassificationForecastResult / classification_forecast | [classification_forecast.py](../../src/robotorchan/temporal/classification_forecast.py) | 周辺確率・同時確率サンプル・ラベル軌跡 |
| multitask_classification_forecast | [classification_multitask.py](../../src/robotorchan/temporal/classification_multitask.py) | 時間・タスク格子 |
| recursive_classification_forecast | [classification_recursive.py](../../src/robotorchan/temporal/classification_recursive.py) | 有限状態格子・状態遷移 |
| scenario_classification_forecast / recursive_scenario_classification_forecast | [classification_scenarios.py](../../src/robotorchan/temporal/classification_scenarios.py) | 外生経路の混合 |
| evaluate_classification_forecast | [classification_metrics.py](../../src/robotorchan/temporal/classification_metrics.py) | ホライズン別評価 |
| rolling_classification_backtest | [classification_validation.py](../../src/robotorchan/temporal/classification_validation.py) | 起点ごとの履歴制限 |
| rolling_temperature_calibration | [classification_calibration.py](../../src/robotorchan/temporal/classification_calibration.py) | 到着済みラベルによる温度推定 |
| prequential_classification | [classification_online.py](../../src/robotorchan/temporal/classification_online.py) | ドリフト診断・モデル再構築 |

すべて robotorchan.temporal から公開される。モデルのハイパーパラメータ選択は呼び出し側の責務であり、予測関数は学習を行わない。学習済みモデルを eval に切り替える。推論のみなら torch.no_grad を使うが、校正器の fit や勾配ベース最適化には勾配が必要である。

## 3. Tensor契約

| 項目 | 形状 |
| --- | --- |
| 固定未来入力 | (..., H, d) |
| 周辺確率 | (..., H, C) |
| 確率サンプル | (B, ..., H, C) |
| ラベルサンプル | (B, ..., H) |
| MultiTask共有入力 | (H, d) |
| MultiTask周辺確率 | (H, T, C) |
| MultiTask確率サンプル | (B, H, T, C) |
| MultiTaskラベルサンプル | (B, H, T) |
| 再帰履歴 | (N,) |
| 再帰外生特徴量 | (H, p) |
| 固定入力シナリオ | (S, H, d) |
| 再帰シナリオ | (S, H, p) |
| Rolling-origin確率 | (O, H, C) |
| Rolling-originラベル | (O, H) |

B はサンプル数、H は時間方向の点数、C はクラス数、T はタスク数、O は起点数、S はシナリオ数。入力は浮動小数点、有限値、モデルと同一 dtype/device とする。クラス確率は有限で、非負かつ総和1でなければならない。H=1 でも予測軸を維持する。MultiTask は通常のバッチ軸とは異なる明示的なタスク軸を持つ。

## 4. 固定未来入力の予測

classification_forecast に学習済みモデルと既知の未来入力を渡す。num_samples=0 は predict_proba を利用する。正の num_samples は sample_class_probabilities による確率サンプルを生成し、その平均を予測確率とする。sample_labels=True は確率サンプルを条件としたカテゴリラベルを生成する。乱数を含むためサンプル数と seed を記録する。サンプル数を増やすと Monte Carlo 誤差を抑えられるが、計算時間とメモリが増える。

ClassificationForecastResult の predictive_entropy は確率のエントロピー、epistemic_variance と mutual_information は固定入力に対する確率サンプルに基づく診断。ラベルサンプルがある場合に event_probability でクラス集合への期間内到達確率を求める。MultiTaskではタスク別の値になる。再帰・シナリオ混合の epistemic_variance と mutual_information は None となる。None は未定義でありゼロではない。

## 5. 再帰予測・経過時間

history は昇順の有限ラベル、response_lags はゼロを直近観測とするラグ。encoding=one_hot は各ラグの C 個の指示変数を順に連結する。index は数値ラベルを使用する。future_features の各行をラグ特徴量の後ろへ連結する。学習用の一段階遷移行もこの順序に合わせる。未来外生変数がターゲット時点の情報なら予測起点で既知またはシナリオとして供給されること。

mode=joint は全候補状態から同時に確率を抽選する。max_joint_points の上限を超える場合は例外となり、自動で marginal に切り替えない。mode=marginal は訪問状態の周辺確率を使用する別の近似である。非GP単体モデルでは marginal を選択する。再帰サンプルは2以上を指定する。

history_times と target_times を同時指定すると物理的経過時間のラグを使う。history と同一 dtype/device の厳密な昇順時刻を渡す。max_age は要求時刻から採用観測までの最大許容差。対象履歴が不足すれば例外とする。観測間隔が不規則なら時間差も外生特徴量に加えることを検討する。浮動小数点の境界と時刻スケールには注意する。

## 6. シナリオ予測

scenario_classification_forecast は固定未来入力の経路、recursive_scenario_classification_forecast は外生変数経路を受け取る。weights は非負で正の総和を持つ一次元Tensor。省略時は等重み。固定入力の周辺確率はシナリオ別予測の重み付き平均となる。サンプル生成は軌跡ごとにシナリオを選ぶ。再帰シナリオは軌跡の経験平均を返す。シナリオの生成・重みの推定は呼び出し側の責務であり、時刻ごとの独立な摂動だけで経路相関をモデル化したことにはならない。

## 7. MultiTaskと高度な分類モデル

Long-format は共有入力と task_ids を渡し、学習済みモデルの task_feature と位置を一致させる。指定タスク順で結果を返す。Block-design は task_ids を省略し、モデル内部のタスク順序を利用する。二値Block-designの同時サンプリングは制限されているので時刻間依存が必要なら Long-format を使う。

| モデル系列 | 周辺予測 | 同時確率軌跡 | 注意 |
| --- | --- | --- | --- |
| Standard / Mixed | 可 | 可 | カテゴリ符号化 |
| MultiTask / Kronecker | 可 | 一部制限 | 二値Block-design |
| PCA / PLS / Random Projection | 可 | 可 | 元入力と削減入力 |
| SAAS / MAP-SAAS / ALEBO | 可 | 可 | ALEBOは埋め込み座標 |
| Joint Encoder / Deep GP / IBNN | 可 | 可 | 学習とサンプリングの近似 |
| Nonstationary / Spectral Mixture | 可 | 可 | 時間構造はカーネル設定に依存 |
| Multi-Fidelity / Mixed Multi-Fidelity | 可 | 可 | 時刻と忠実度は独立した意味を持つ |
| Label Noise / Contaminated | 可 | 可 | 観測ラベルと真値の区別 |
| Continuous / Categorical Uncertain Input | 可 | 可 | 通常入力API。入力積分は別API |
| Random Forest / Extra Trees / Boosting | 可 | 不可 | 単体の確率を事後サンプルと扱わない |
| 分類アンサンブル | 可 | メンバー共有 | 経験的なモデル分布 |

表は代表モデルの接続範囲を示す。全組合せ・全カーネル・全デバイスの検証を意味しない。

## 8. Rolling-originと校正

rolling_classification_backtest は times、labels、origins、horizons、num_classes と predictor を受け取る。origins は行番号の昇順で、全ホライズンが評価対象に存在すること。predictor は利用可能な履歴時刻、マスク済みラベル、未来時刻を受け取る。モデル、前処理、特徴量選択を起点ごとに構築する。コールバックが外部の未来データを参照することまでは自動検出できない。

rolling_temperature_calibration の origin_times は起点時刻、target_times は各起点・ホライズンの対象時刻、available_times はラベルの取得可能時刻。max_count は直近の発行起点数、min_count は校正に必要な最小ラベル数。データ不足時は温度1。戻り値の probabilities、temperatures、count を可視化する。温度が変わっただけで将来の精度が改善したとは判断しない。校正用履歴に対する NLL と、未知の評価対象に対する NLL を分けて報告する。校正結果は周辺確率のみであり、元のラベルサンプルを書き換えない。

evaluate_classification_forecast は Accuracy、NLL、全クラスBrier、等幅top-label ECE をホライズン別に返す。ordinal=True なら中央値による順位MAEとRPSを追加する。count と合わせて評価し、欠損で有効観測がないホライズンは NaN とする。

## 9. 適応的再学習

prequential_classification は時刻順に1行ずつ予測する。初期学習には initial_size より前の利用可能ラベルのみを使用する。fit_model は選択された X、整数ラベル Y から学習済み分類モデルを構築して返す。クラス数を全期間で固定する。少数クラスがウィンドウ内に存在しない場合の学習可否はモデル仕様を確認する。

RetrainingPolicy は warning_threshold、retrain_threshold、min_interval、max_interval を持つ。分類の forget 判定は Window Refit として実行する。update はモデル維持であり、Gaussian streaming更新ではない。full_refit は全到着済み履歴で再構築する。初期学習と再学習後にCUSUMをリセットする。未到着ラベルは後で処理し、重複して誤差を加算しない。

OnlineClassificationResult は probabilities、targets、prediction_rows、drift_scores、actions、metrics を保持する。現在行の真値は予測を発行する前に使用しない。ドリフト閾値は例示値のまま実運用に適用せず、正常履歴で誤警報率を調べる。最終時刻以降に到着するラベルは事後評価に含まれ得るが、その実行中の更新には使われない。

## 10. BO・ALと候補提案

時刻をモデル入力に含めたまま既存 qPredictiveEntropy、qBALD、分類確率制約付き qEI を利用できる。時刻が操作不可能なら固定する。未来時刻の範囲を最適化する例は観測予定を選べる場合に限る。MixedVariableSpace のカテゴリを学習時と一致させる。q=2 は2候補の提案であり、必ずしも連続した2時刻ではない。分類実行可能確率の積は周辺独立仮定であり、厳密な期間内安全確率ではない。

## 11. Benchmark

[予測比較](../../src/robotorchan/benchmarks/temporal_classification.py) は frequency、persistence、gp、forest、recursive_joint、recursive_marginal を共通起点で比較する。[適応・校正比較](../../src/robotorchan/benchmarks/temporal_classification_adaptation.py) は frozen、full、window、adaptive の更新方針と、同一予測の温度校正前後を別実験として比較する。

定常・非定常・不規則・遅延の合成系列を使用し、二値・多クラス・順序を区別する。共通 seed、初期学習予算、各再学習の最適化ステップを記録する。再学習回数は方式間で異なる。予測比較と更新比較は予測起点の契約が異なるため一つの順位表に混ぜない。実行スクリプトは [Benchmark README](../../benchmarks/README.md) を参照する。合成実験の結果を製造実データへの性能保証と解釈しない。

共通の `robotorchan.workflow.forecast` と `backtest_forecast` は分類・順序回帰の予測経路も選択できる。モデル構築と学習は別の責務であり、分類確率と潜在事後分布を混同しない。[共通Workflow](../capability_workflow.md)を参照する。

[実データ応用事例](../../examples/notebooks/case_studies/README.md)では、大気質の将来ラベル予測と油圧設備の状態分類を扱う。後者のクラス構成は時系列分割によって偏るため、未知クラスの出現、学習側のクラス分布、基準手法を確認する。詳細な評価条件と限界は[時系列ベンチマーク](../../benchmarks/temporal/results/2026-12-08/README.md)にまとめている。設備状態分類は残存寿命予測とは異なる。

## 12. トラブルシューティング

| 症状 | 確認事項 |
| --- | --- |
| 学習時の入力次元エラー | 元入力・削減後入力・タスク列の責務 |
| 予測時の確率軸不足 | H=1、クラス数、タスク軸 |
| Joint lattice の上限超過 | ラグ数・クラス数・ホライズン、明示的な marginal の選択 |
| 非GPでサンプリング例外 | 周辺予測またはアンサンブルを使用 |
| 校正温度が1のまま | 利用可能ラベル数、最小件数、校正集合のNLL |
| 再学習時のクラス不足 | ウィンドウを延長、クラス支持を確認 |
| 評価値が不自然に良い | 未来特徴量・遅延ラベル・全期間での前処理を確認 |

