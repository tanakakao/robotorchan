# シンボリック方程式と残差GP

[理論](../theory/physics_symbolic.md) | [Notebook 99](../../examples/notebooks/99_physics_symbolic.ipynb)

## APIと選択

| 目的 | API |
| --- | --- |
| 既知・外部数式 | SymbolicPhysicalLaw, import_symbolic_expression |
| 候補項生成 | EquationLibrary, polynomial_equation_library |
| 静的応答・微分値の同定 | fit_sparse_equations |
| 複数軌道のODE同定 | fit_trajectory_equations |
| 独立データ評価 | validate_equations, equation_rollout |
| 閾値選択 | select_sparse_equations |
| 係数校正 | equation_calibration |
| 外部係数行列 | import_equation_coefficients |

## 1. 候補項とGP

候補ライブラリを `fit_sparse_equations` に渡し、`result.to_law(output=0, trainable=True)` で物理式を構築する。`PhysicsMean(law)` を `SingleTaskGP` の `mean_module` に指定し、物理出力単位で学習する場合は `outcome_transform=None` とする。完全な実行手順は冒頭のNotebook 99の第1節を参照。

入力は物理単位の浮動小数点Tensor。ターゲットは (n,) または (n,m)。
係数は (候補項数, 出力数)。threshold はRMSスケール後の係数の閾値で、
ridge は正規化係数に対する正則化。trainable=False が既定。
固定アフィン変換を使う場合は PhysicsMean とGP変換を一致させる。
数式構造を再構築してから state_dict をロードする。選択項が多すぎる場合は
制限付き数式の長さ・複雑さ上限により to_law が拒否することがある。

## 2. 時系列と検証

`fit_trajectory_equations` に訓練軌道を渡し、`validate_equations` に独立評価軌道と積分刻み幅 `max_step` を指定する。実行例はNotebook 99の第2節を参照。

各軌道は (times, states) の組で、時刻は厳密に増加し、states は (n,d)。
観測済み微分を derivatives に渡せる。未指定時は内部点の3点差分。
訓練・閾値選択・最終評価を分け、差分を分割前に計算しない。
軌道予測は初期値以外の評価観測を利用しない。剛性系や制御入力系ではない。
max_step を小さくしたときの解の安定性を確認する。

軌道から微分教師を構築する部品は `trajectory_derivative_data` です。
疎な方程式推定の結果は `SparseEquationResult`、独立軌道の検証結果は
`EquationValidation` に保持します。

## 3. 係数不確実性

equation_calibration は選択された係数だけを推論する GaussianCalibration と
初期ベクトルを返す。独立の校正データ、正の観測分散、PSD残差共分散、
係数順に対応した事前分布を明示する。校正推論と予測モーメントは
[Bayesian calibration](physics_calibration.md) を参照。
同じ観測を発見時の情報事前分布と尤度の双方に二重利用しない。
固定・学習済み係数の残差GPは通常のBO/ALで使用できるが、
完全な校正混合事後分布の獲得関数は未提供。

## 4. 外部ツールのデータ交換

PySRやSymPy等の出力から対応するPython形式の文字列を明示的に用意し、
import_symbolic_expression に渡す。許可演算は四則演算、べき乗、単項符号、
sin/cos/tanh/exp/log/sqrt/abs。Piecewise、任意関数、属性アクセス、
未定義記号は拒否する。外部オブジェクトの自動評価は行わない。

PySINDy形式の係数 (出力数, 候補項数) は import_equation_coefficients に
渡す。候補関数の順序・名前・スケールを外部と明示的に一致させる。
例えば外部の x0 x1 表記は x0*x1 に変換してから渡す。
ゼロ係数は除外される。外部パッケージは必須依存ではなく、
実際のバックエンドによる探索・実行環境のE2E検証は対象外。
