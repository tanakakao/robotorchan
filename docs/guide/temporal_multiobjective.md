# 動的多目的・制約付きベイズ最適化

時刻によって変化する複数の目的と連続制約を、独立した時系列 GP でモデル化する。
目的は最大化に統一し、制約出力は非正の場合に実行可能とする。

## APIと利用手順

1. [`make_dynamic_model_list`](../../src/robotorchan/models/temporal/multiobjective.py) で利用可能な履歴から目的・制約の独立GPを構築し、各メンバーを学習する。
2. [`make_temporal_logehvi`](../../src/robotorchan/acquisition/temporal_multiobjective.py) に目標時刻の参照入力、参照点、目的列・制約列を渡す。
3. [`optimize_acqf_at_time`](../../src/robotorchan/optim/dynamic.py) で評価時刻を固定して候補を提案する。

実行可能なコードと可視化は [Notebook 83](../../examples/notebooks/83_dynamic_multiobjective.ipynb) を参照。

## 理論と制限

参照集合は目標時刻での事後平均によって構成する。過去の目的値を
そのまま現在の Pareto front とする方法とは異なる。参照点は目的の
悪い側に設定する。入力制約がある場合は参照集合も実行可能領域から生成する。

制約の事後平均による参照集合のフィルタリングと、候補の MC サンプルごとの
制約評価は異なる。この方法は plug-in logEHVI であり、参照 Pareto front の
不確実性を積分する noisy EHVI ではない。安全性保証もない。
異なる時刻の未到着候補を同時刻の改善に算入しない。未到着結果は
学習から除外するが、将来の情報価値を積分する非同期獲得関数ではない。

モデルの出力は独立で、同一行の全出力が同時に到着することを仮定する。
出力別の到着時刻と欠測を扱う Decoupled BO は別の契約を必要とする。
逐次シミュレーションは既存 run_temporal_al のモデル・獲得関数コールバック
を再利用できる。統合テストでは q=1/2 と遅延結果の除外を検証する。

## 分類制約と対数獲得関数

[TemporalLogFeasibility](../../src/robotorchan/acquisition/temporal_feasibility.py)
は LogEI や qLogEHVI の値に実行可能確率の対数を加える。
許容クラス集合は二値・多クラス・順序分類で共通の確率列インデックスで指定する。
q 点の確率積は独立性を仮定した近似であり、最小確率による集約はヒューリスティックである。
目的と制約の依存も積形式ではモデル化しない。保留点の共同幻想推論は未対応。
分類器の学習は判断時刻までに到着したラベルだけで行う。

## 安全性スクリーニング

[optimize_temporal_safe_acqf](../../src/robotorchan/optim/temporal_safe.py)
は時間固定 Sobol 探索と既存の連続安全制約の信頼限界を組み合わせる。
上限制約では予測平均に標準偏差の sqrt(beta) 倍を加えた値が閾値以下であることを要求する。
下限制約は下側信頼限界を使う。q 点すべてが基準を満たす必要があり、
安全候補を発見できなければ失敗とする。急激なドリフト下の真の安全性、
到達可能性、連続時間軌道の安全性を保証するものではない。

## ロバストな候補評価

[TemporalRobustAcquisition](../../src/robotorchan/acquisition/temporal_robust.py)
は同一時刻の操作や環境変数に指定したオフセットを加え、各シナリオの獲得効用を
既存のリスク集約で評価する。時間列は摂動対象から除外する。
期待値、最悪値、下側分位点等を選択できるが、これは獲得効用の集約であり、
目的関数の事後サンプル上でリスクを計算する robust BO とは区別する。
対数獲得関数には線形効用の期待値を直接適用しない。
全シナリオでの入力実行可能性は利用者が制約として指定する必要がある。
絶対値の環境予測と確率重みには既存の ForecastAwareAcquisition を利用できる。

## 出力別到着・多忠実度・費用予算

[TemporalEvaluationHistory](../../src/robotorchan/temporal/decoupled_history.py)
は評価開始、完了、出力別到着、評価マスク、出力別費用を区別する。
入力時刻は評価完了時刻であり、未到着の出力は学習データに含めない。
未到着マスクは開始済みで未解決の出力だけを表す。

[make_temporal_decoupled_model](../../src/robotorchan/models/temporal/decoupled.py)
は出力ごとの観測済み履歴から独立GPを構築する。各モデルを個別に学習する。
多忠実度の場合は時空間の積カーネルとネイティブの data fidelity カーネルを用いる。
忠実度と時刻は異なる座標とし、忠実度は単位区間に正規化する。
各出力に初期観測が必要である。

[optimize_temporal_decoupled](../../src/robotorchan/optim/temporal_decoupled.py)
は評価時刻を固定し、有限個の忠実度と評価マスクを既存の Decoupled optimizer で比較する。
q 点の忠実度は共通であり、評価マスクは点ごとに異なってよい。
KG の終端意思決定集合には将来時刻と目的の忠実度を指定する。
候補の評価時刻と終端時刻は同一でなくてよいが、終端で利用可能な観測だけを
評価対象とすることは呼び出し側の責任である。現時点の KG は保留評価を幻想推論しない。
予算には既存予約も反映される。候補選択は予算を消費せず、
実験開始前の予約、完了後の実費確定は CostBudget の操作として分離する。
費用は忠実度別・出力別の既知の加算費用であり、入力依存の確率的費用や
評価時間そのものの最適化、並列設備のスケジューリングは別の拡張である。
