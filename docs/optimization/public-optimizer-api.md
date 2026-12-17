# 最適化器の公開 API

BoTorch の獲得関数体系を保ち、任意の名前付き optimizer 選択を追加します。入口は `from robotorchan.optim import optimize_acqf` です。既定の `optimizer="botorch"` は BoTorch 標準 backend に委譲します。`botorch.optim.optimize_acqf` の直接利用も有効です。

## 名前付き backend

`botorch`、`torch_adam`、`torch_adamw`、`torch_sgd`、`random`、`sobol`、`de`、`cmaes`、`ga`、`pso`、`hybrid` を選べます。

backend 固有の制御は `optimizer_options`、BoTorch と意味が同じ共通引数は明示的な引数に置きます。未対応の組合せは引数を無視せず拒否します。

Mixed GA は `optimizer="ga"` と離散変数の指定で選択できます。専用 backend の直接利用も可能です。ベクトル値 NSGA-II は `robotorchan.optim.backends` の専用 API であり、通常のスカラー獲得関数最適化とは区別します。追加の runtime 依存が必要なのはこの集合では CMA-ES のみで、`cmaes` extra を導入してください。

## Random・Sobol の大規模候補評価

候補集合が大きい場合、`optimizer_options={"batch_limit": 128}` で獲得関数を
最大128組ずつ評価できます。q-batch 内の点は分割せず、全候補の最大値を選択します。

```python
candidate, value = optimize_acqf(
    acquisition,
    bounds,
    q=2,
    optimizer="sobol",
    raw_samples=4096,
    optimizer_options={"batch_limit": 128},
    seed=17,
)
```

既定値は `None`（一括評価）です。候補集合の生成・制約判定は従来の一括処理で、
この指定は獲得関数の評価時の中間Tensorを抑えるためのものです。
外側の候補バッチ間で独立したスコアを返す獲得関数に使用してください。
乱数を呼び出しごとに生成する獲得関数やバッチ依存の獲得関数では、
分割の有無によりスコアが変わる可能性があります。
backendの直接呼び出しでは `batch_limit=128` を指定できます。

## 構造化変数空間

`bounds` と `integer_dims` / `categorical_values` による直接指定、または再利用可能な `MixedVariableSpace` で整数・カテゴリを宣言できます。後者では bounds の再指定は不要です。連続変数は暗黙です。[混合変数の実行例](mixed-variable-space.md)を参照してください。

実行前に変数型と capability を照合し、未対応の座標を丸め・無視しません。固定値も整数・カテゴリ領域に対して検証します。

backend の直接利用と低水準引数も公開されています。`MixedVariableSpace` は共通 dispatch の契約であり、低水準引数を置き換えません。曖昧な二重宣言を拒否する backend に両方を渡すとエラーになります。

対応する Random・Sobol・DE・GA・PSO・Hybrid へ変数空間を渡します。勾配 Torch は整数・カテゴリ、PSO はカテゴリを拒否します。`optimizer="botorch"` は離散次元がない場合は連続最適化、離散次元がある場合は mixed backend に委譲します。`variable_space` から合法な離散割当てを自動列挙します。`optimizer_options={"fixed_features_list": [...]}` で明示的に割当てを指定する場合はそれを優先します。

自動列挙は固定コンテキストを反映した直積を対象とし、既定上限は1024です。`optimizer_options={"max_combinations": 2048}` のように変更できます。上限超過時は停止し、暗黙の切り捨てや optimizer 変更は行いません。専用の `optimize_acqf_mixed_botorch` を直接呼ぶ場合は従来どおり割当てを渡します。q > 1 の標準 mixed 経路はBoTorchの逐次候補生成であり、点間制約やmixed one-shotの汎用解法ではありません。

## 候補制約

`robotorchan.optim` から公開しています。

```python
import torch

from robotorchan.optim import CandidateConstraints, optimize_acqf

constraints = CandidateConstraints(
    nonlinear_inequality_constraints=((lambda x: x.new_tensor(0.8) - x[0], True),),
)

candidate, value = optimize_acqf(
    acquisition,
    bounds,
    q=1,
    constraints=constraints,
    batch_initial_conditions=feasible_initial_conditions,
)
```


非線形 tuple は BoTorch 標準の `(callable, is_intrapoint)` です。実行可能性は `g(X) >= 0`、点内 callable の入力は `[d]`、点間は `[q, d]` です。

共通の `optimize_acqf` と対応する個別 backend 関数では、`CandidateConstraints` に
まとめず、BoTorch と同じ名前の制約引数を直接指定することもできます。

```python
candidate, value = optimize_acqf(
    acquisition,
    bounds,
    q=1,
    optimizer="ga",
    inequality_constraints=linear_inequalities,
    equality_constraints=linear_equalities,
)
```

`constraints=CandidateConstraints(...)` も引き続き利用できます。両形式は同じ
共通評価処理へ正規化され、同時指定は `ValueError` になります。
未対応の制約形式は optimizer の capability 検査で拒否します。

型 alias `LinearConstraint`、`NonlinearConstraint`、`NonlinearConstraintCallable` も公開しますが、標準 tuple を別 class で包む必要はありません。

出力制約は獲得関数固有の BoTorch 契約に従い、`CandidateConstraints` を経由しません。

## BoTorch 初期値 generator

既定経路は `batch_initial_conditions`、`ic_generator`、`ic_gen_kwargs` を公開します。特に非線形候補制約では実行可能な restart が必要なため、明示的な初期値またはそれを構成する generator を指定できます。

BoTorch の意味を保って同 backend だけへ渡します。他の名前付き最適化器は generator 引数を無視せず拒否します。

### 非線形の実行可能性エラー

明示的初期値の形状、dtype、device、有限性、box、非線形実行可能性を全 restart で検証し、不正なら最適化前に失敗します。

任意の非線形実行可能領域が非空であることは証明しません。generator が実行可能点を作れない場合や、妥当な初期化後に BoTorch・SciPy が失敗した場合は元のエラーを伝えます。無制約探索への暗黙の fallback はありません。
