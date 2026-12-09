# Temporal Active Learning 実装ガイド

対応する[理論](../theory/temporal_active_learning.md)では、将来予測領域の情報量と未到着観測の条件付けを導出する。
実行例と可視化は[Notebook 82](../../examples/notebooks/82_temporal_active_learning.ipynb)を参照する。

## 1. 構成と担当範囲

| 目的 | クラス・関数 | 担当 |
| --- | --- | --- |
| 回帰の将来分散削減 | TemporalIntegratedVarianceReduction | Implemented |
| 結合ガウス情報量 | TemporalInformationGain | Implemented |
| 候補自身の情報量 | TemporalUncertainty | Implemented |
| 境界重み付き分散削減 | TemporalLevelSetReduction | Extended |
| 未到着観測への条件付け | TemporalConditionalVarianceReduction / TemporalConditionalInformationGain / TemporalConditionalLevelSetReduction | Extended |
| 分類の通常AL | make_temporal_classification_acquisition | Delegated |
| 分類の将来ラベル情報量 | TemporalClassificationInformationGain | Implemented |
| 費用・遅延 | TemporalCostAwareAcquisition | Extended |
| 逐次観測 | run_temporal_al | Implemented |

回帰系は[temporal_active.py](../../src/robotorchan/acquisition/temporal_active.py)、
分類系は[temporal_classification.py](../../src/robotorchan/acquisition/temporal_classification.py)、
費用は[temporal_cost.py](../../src/robotorchan/acquisition/temporal_cost.py)を参照する。

## 2. Tensor契約とモデル選択

候補は t-batch × q × d、参照点は m × d、未到着入力は p × d。
時刻・操作変数・コンテキストを同じ列順で保持する。回帰系は単一出力ガウス事後分布と結合共分散を必要とする。
単に平均と分散を返すモデルでは候補と参照の相関を計算できない。
分類系は num_classes と sample_class_probabilities を使用し、サンプル × t-batch × 点数 × クラス数を要求する。
二値ラベルは浮動小数、マルチクラス・順序ラベルは整数の既存モデル契約に従う。

## 3. 回帰の内部計算

TemporalIntegratedVarianceReduction.forward は候補と参照を結合して posterior を一度取得する。
候補共分散に観測ノイズを加え、Cholesky分解と三角行列求解から参照点の分散削減を求める。
逆行列を直接構成せず、候補間の相関を保持する。
TemporalInformationGain は参照共分散にも正則化を加え、条件付き候補共分散と元の候補共分散の対数行列式差を計算する。
TemporalUncertainty は参照集合を必要としない。
TemporalLevelSetReduction は構築時の超過確率から境界重みを作り、IVRの計算を再利用する。

条件付きクラスの forward は未到着入力を候補に連結し、結合効用から未到着入力単独の効用を引く。
set_X_pending により入力集合を更新・解除できる。境界重みは現在の事後分布で固定される。
観測分散は標準偏差ではなく分散を指定する。

## 4. 分類の内部計算

make_temporal_classification_acquisition は既存の entropy、margin、BALD、probability variance、straddle の実装を選択する。
TemporalClassificationInformationGain.forward は未到着入力・候補・参照を一括してサンプリングし、
候補ラベル列の全組合せの確率と参照ラベル確率の積をサンプル平均する。
_label_information は結合確率と周辺確率の積から相互情報量を計算する。
未到着ラベルの周辺化は同じ結合確率から行うため、別々のMonte Carlo推定値を引く方式ではない。
列挙は256状態までに制限される。例えば3クラスでは候補と未到着点の合計が5点までである。
通常の分類獲得関数と将来予測を対象にするEPIGは目的に応じて選択する。
確率サンプルは確率的なので、勾配ベース最適化の安定性は別途検証が必要である。

## 5. 費用と予測シナリオ

TemporalCostAwareAcquisition は基礎獲得関数の非負効用を受け取り、
候補ごとの正の費用と非負遅延からバッチ費用・最大遅延を計算する。
費用関数と遅延関数は候補の最後の特徴次元を除いた形状を返す。
予測シナリオとの合成は既存の ForecastAwareAcquisition を利用できる。
費用がシナリオ依存ならラッパーの順序により評価対象が変わる。

## 6. 逐次観測ループ

[run_temporal_al](../../src/robotorchan/optim/temporal_active.py) は
意思決定時刻、対象時刻、到着時刻の配列を受け取る。
各反復で到着済みの行だけを選び、到着順に並べ、select_training と window_size を適用する。
fit_model コールバックがモデルを構築・学習し、make_acquisition が現在のモデルと未到着入力から獲得関数を構築する。
候補生成は既存の時刻固定Optimizerに委譲し、MixedVariableSpace と CandidateConstraints を利用する。
時刻とコンテキストは最適化対象ではなく固定特徴として扱う。
evaluate はシミュレーション上の結果を生成するが、到着時刻までは学習に公開しない。
結果には候補・観測値・各時刻・学習件数・獲得値・保持行番号が記録される。
実験装置への非同期ジョブ投入や永続的な実験管理はこのループの責務ではない。

### 予測Contextを用いる逐次AL

`run_temporal_al` に `forecast_scenarios` (rounds, scenarios, context_dim)、任意の `forecast_weights` (rounds, scenarios) を渡すと、既存の獲得関数をシナリオ別に評価し、重み付き効用で候補を選択する。通常の非負情報量は `forecast_log_utility=False`、対数効用を返すコールバックには True を指定する。Contextは全q点に共通で、時間座標とは分離する。カテゴリ値は MixedVariableSpace の許容値に従う。

`contexts` は実現値として候補確定後にのみ使用する。予測ありの場合、未到着入力のうち評価時刻が意思決定時刻以下の行のみを獲得関数に渡す。評価時にContextが観測されるという仮定であり、将来の未実施予約の未知Contextは条件付き情報量の対象外とする。未知Contextの結合予測による予約情報価値は未対応である。学習は引き続き到着済みラベルだけを利用する。

入力制約は全予測シナリオに適用するが、実現値がその外にある場合の制約違反は自動的に防止できない。費用がContextに依存するなら make_acquisition 内で TemporalCostAwareAcquisition を構築する。参照集合と予測シナリオの生成は、意思決定時点までに利用できる情報だけで行う責務が呼出側にある。専用実行例は[Notebook 87](../../examples/notebooks/87_temporal_contextual_bo_al.ipynb)を参照する。

## 7. 保持方針

[TemporalDriftRetention](../../src/robotorchan/temporal/active_retention.py) は隣接窓の標準化平均差で保持範囲を切り替える。
分類ではクラス確率やone-hot特徴による分布比較が適切である。
保持方針はステートレスであり、過去データを恒久的に破棄する再開始境界ではない。
サンプリング方針の変化による見かけのドリフトにも注意する。

## 8. 適用と検証の境界

回帰の条件付き情報量は独立同分散の観測ノイズを仮定する。
分類のEPIGは有限サンプル近似であり、参照ラベル全体の結合情報量ではない。
境界推定は固定境界重みを用いる代理基準である。
Mixed・制約・qバッチの対応はOptimizer固有の能力に従う。
Random、Sobol、DEの回帰統合、およびRandom、SobolのMixed分類統合は
[テスト群](../../tests/temporal)で検証する。全モデルと全Optimizerの直積を保証するものではない。

## 9. 共通APIと評価の接続

既存の `create_acquisition` で対応する時系列獲得関数やBuilderを生成し、`create_optimizer` で時刻固定探索等を設定できる。`ProblemSpec(temporal=True, ...)` による静的判定と、実際の事後分布・参照点・Pending・費用契約の検証を区別する。[共通FactoryとStudy](../capability_workflow.md)を参照する。分類ALや異種出力の全構成を通常のスカラーStudyに自動接続するものではない。

実データの回顧的な測定選択例は[応用事例Notebook](../../examples/notebooks/case_studies/README.md)、実験予算・遅延条件・評価の限界は[定量評価レポート](../../benchmarks/temporal/results/2026-12-08/README.md)を参照する。回顧的評価は候補の真値を外部評価器として利用するが、未選択または未到着の真値をモデル学習・獲得関数へ渡さない。将来の実際の測定成功率を保証するものではない。
