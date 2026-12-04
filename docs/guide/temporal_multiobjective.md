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
評価対象とすることは通常の KG では呼び出し側の責任である。以下の期限付き KG は保留評価も幻想推論する。
予算には既存予約も反映される。候補選択は予算を消費せず、
実験開始前の予約、完了後の実費確定は CostBudget の操作として分離する。
基本の最適化では忠実度別・出力別の既知の加算費用を用いる。
評価時間そのものの最適化や並列設備のスケジューリングは未対応である。


## 候補別・出力別忠実度と確率的費用

[optimize_temporal_mixed_fidelity](../../src/robotorchan/optim/temporal_mixed_fidelity.py)
は同じ評価完了時刻の q 点について、点別の忠実度と評価マスクを列挙する。
[optimize_temporal_output_fidelity](../../src/robotorchan/optim/temporal_output_fidelity.py)
は同一物理設計でも出力別に忠実度を選択する。選択した出力のみ一出力ずつ
展開した入力で獲得関数を評価し、物理設計、マスク、出力別忠実度、効用スコア、
予約費用を返す。物理設計の忠実度列はプレースホルダーであり、
出力別忠実度行列を実験実施時に使用する。出力別展開では点間制約は未対応である。
いずれも有限個の割当てと Sobol 候補の探索であり、大規模な割当てでは
組合せ数上限に達する。one-shot 獲得関数の補助変数には対応しない。

[TemporalScenarioCost](../../src/robotorchan/temporal/cost.py)
は各シナリオで選択された出力費用の合計を計算してから、平均と経験分位点を求める。
出力間・候補間の費用依存を共同シナリオとして保持できる。
予約費用は平均と指定信頼水準の経験分位点の大きい方とする。
正の効用は期待費用で除し、負の効用は期待費用を乗じる既存の順位付け規約を使う。
これは効用と逆費用の積の期待値を推定する方法ではない。
経験分位点は校正された確率保証や実費の上限ではなく、実費超過は記録する必要がある。

## 期限付き情報価値と Pending

[TemporalDecoupledInformationGain および TemporalDecoupledKnowledgeGradient](../../src/robotorchan/acquisition/temporal_decoupled.py)
は判断時刻と終端期限を指定し、期限内に到着する観測のみを情報価値に含める。
既に開始された未解決の観測のうち、期限内に到着予定のものを Pending 集合とする。
到着時刻の予測には判断時点で既知の計画値を使い、実際の将来到着時刻や未観測の値を
後知恵で使用してはならない。期限超過の評価も支払いマスクからは除外しない。

Gaussian EPIG は同一出力の共同情報利得から Pending の情報利得を差し引く。
Gaussian KG は共同観測後と Pending のみの期待終端効用を別の幻想積分で近似する。
有限サンプルによる KG 差分は負になることもある。

## 異種出力のモデルと能動学習

[make_temporal_heterogeneous_model](../../src/robotorchan/models/temporal/heterogeneous.py)
は回帰、二値、多クラス、順序回帰を独立したモデルとして構築する。
各出力の到着済み履歴のみを抽出し、回帰は Gaussian、分類は Bernoulli、
Softmax、Ordered Probit の観測モデルを維持する。モデル生成後は各子モデルを学習する。
分類の潜在クラス数と意味上の出力数は区別する。
履歴件数または経過時間で観測の保持範囲を制限できる。
出力別忠実度を持つ異種出力モデルは未対応であり、専用忠実度カーネルを仮定しない。

TemporalHeterogeneousInformationGain は回帰の将来潜在ベクトルに対する条件付き
相互情報量と、分類の将来参照点ごとの条件付き予測ラベル相互情報量を重み付きで集約する。
出力ごとの予測対象が異なるため、重みは利用者が効用尺度に合わせて指定する。
分類では Pending と新規観測の共同ラベル状態を同じ確率サンプルから積分し、
Pending のみの情報量を差し引く。共同ラベル状態数は一出力あたり 256 以下とする。

## 異種出力の期限付き Particle KG

TemporalDecoupledParticleKnowledgeGradient は既存の Particle KG の
incremental_value を利用する。終端の有限意思決定集合における回帰潜在値と
分類確率の共同粒子を生成し、利用者の効用関数で目的や分類制約を評価する。
Gaussian 観測では明示した観測分散を用い、カテゴリ観測ではクラス確率を尤度とする。
新規観測と Pending の共同観測、Pending のみの二つの尤度重みを同一粒子・幻想観測から
計算し、最大期待終端効用の差を幻想観測について平均する。
すべての新規観測が期限超過の場合は追加価値をゼロとする。
粒子数が少ない場合や尤度が集中する場合には近似誤差が大きくなり、
有限標本の KG は負になることがある。離散幻想ラベルを含むため微分不要探索を使う。
これは独立した出力モデルに対する有限集合の一段先読みであり、
相関出力の共同事後分布、多段先読み、実時間スケジューラを提供するものではない。
