# 可視化 API

可視化は `robotorchan.visualization` に集約しています。既存の BoTorch モデル・獲得関数、
robotorchan の結果オブジェクトや Tensor を利用します。描画のための再学習は不要です。

## インストール

Matplotlib（既定）と Plotly はオプション依存です。

```bash
python -m pip install "robotorchan[visualization]"
python -m pip install "robotorchan[visualization-plotly]"
```

開発版ではリポジトリのルートから `python -m pip install -e ".[visualization,visualization-plotly]"` を実行します。

## 最初の描画

学習済みの単一出力モデルと一次元入力を使う例です。

```python
from robotorchan.visualization import plot_posterior

model.eval()
ax = plot_posterior(model, test_X, train_X=train_X, train_Y=train_Y)
ax.set_xlabel("Temperature")
ax.figure.savefig("posterior.png", dpi=300, bbox_inches="tight")
```

戻り値は Matplotlib Axes、`backend="plotly"` の場合は Plotly Figure です。
表示、保存、close は呼出側の責務です。既存 Axes / Figure を渡して合成できます。

## 描画スタイルの指定

共通スタイルは直接指定、辞書、または `PlotStyle` の3方式で指定できます。

```python
from robotorchan.visualization import PlotStyle, plot_posterior

plot_posterior(model, test_X, figsize=(8, 4), grid=True)
plot_posterior(model, test_X, style={"figsize": (8, 4), "grid": True})
plot_posterior(model, test_X, style=PlotStyle(figsize=(8, 4), grid=True))
```

辞書は専用クラスを import せず利用でき、PlotStyle は入力補完や型情報を利用したい場合に便利です。
辞書と PlotStyle はすべての共通描画経路で利用でき、直接指定した項目が優先されます。
元の辞書や PlotStyle は変更されません。未知の共通設定名はエラーになります。

## レポート向け再描画

```python
from robotorchan.visualization import PlotStyle, prepare_posterior_data, render_plot

data = prepare_posterior_data(model, test_X, train_X=train_X, train_Y=train_Y)
style = PlotStyle(figsize=(8, 4), font_size=12, grid=True)
ax = render_plot(
    data,
    style=style,
    title="Posterior prediction",
    series_kwargs={"Mean": {"color": "navy", "linewidth": 2}},
    interval_kwargs={"Mean": {"alpha": 0.15}},
)
fig = render_plot(
    data,
    backend="plotly",
    style=style,
    series_kwargs={"Mean": {"line": {"color": "navy", "width": 2}}},
)
```

共通設定は figsize、font_size、font_family、grid、legend、line_width、marker_size、
interval_alpha、title、xlabel、ylabel、xlim、ylim、xscale、yscale です。
個別の描画関数では適用対象が異なります（例：DAGに数値軸設定はありません）。
呼出時の共通設定は style（辞書または PlotStyle）の設定より優先されます。系列別の native kwargs は対象系列の
共通設定より優先します。Matplotlib の backend_kwargs は局所 rcParams、Plotly は layout です。
二次元の field は render_field と field_kwargs、DAG は node_kwargs / edge_kwargs を利用します。
準備済みデータはモデルを再評価せず再描画できます。PlotData / FieldPlotData の to_dict()
で数値を取り出せます。

## 公開関数一覧

各行は目的別の公開描画関数です。引数は関数の docstring と関連実行例を参照してください。

| 分類 | 関数 |
| --- | --- |
| GP・回帰 | `plot_posterior`、`plot_posterior_slices`、`plot_posterior_samples`、`plot_prediction_surface`、`plot_uncertainty`、`plot_covariance`、`plot_kernel`、`plot_predicted_vs_actual`、`plot_residuals`、`plot_calibration` |
| 関数データ | `plot_functional_curves`、`plot_functional_map` |
| 分類 | `plot_class_probability`、`plot_ordinal_probability`、`plot_classification_uncertainty`、`plot_decision_boundary`、`plot_confusion_matrix`、`plot_reliability_diagram` |
| 探索・最適化 | `plot_acquisition`、`plot_acquisition_batches`、`plot_acquisition_surface`、`plot_candidates`、`plot_optimization_history`、`plot_regret`、`plot_pareto_front`、`plot_hypervolume`、`plot_mixed_slice`、`plot_partial_dependence`、`plot_feasibility`、`plot_probability_of_feasibility`、`plot_trust_region` |
| 能動学習・実験計画 | `plot_learning_curve`、`plot_pool_scores`、`plot_uncertainty_reduction`、`plot_integrated_uncertainty`、`plot_design_scores`、`plot_parameter_information`、`plot_parameter_uncertainty`、`plot_design_covariance` |
| 発展的BO | `plot_fidelity`、`plot_cost_history`、`plot_cost_performance`、`plot_budget`、`plot_safety`、`plot_preference_comparisons`、`plot_preference_probability`、`plot_transfer_weights`、`plot_decoupled_mask`、`plot_decoupled_observations` |
| 時系列 | `plot_forecast`、`plot_classification_forecast`、`plot_forecast_metrics`、`plot_decomposition`、`plot_dynamic_regret`、`plot_dynamic_history`、`plot_evaluation_timeline` |
| 物理・因果・同化 | `plot_physics_prediction`、`plot_physics_residual`、`plot_parameter_posterior`、`plot_calibration_trace`、`plot_identifiability`、`plot_causal_graph`、`plot_intervention_effect`、`plot_assimilation`、`plot_assimilation_uncertainty` |
| 逆問題 | `plot_parameter_pair`、`plot_posterior_predictive`、`plot_smc_ess` |
| ベンチマーク | `plot_benchmark`、`plot_anytime` |

## データ準備・描画の公開API

描画せずに数値を取得したい場合は、次のデータ準備関数を利用します。
関数によって必要なモデル・履歴・結果オブジェクトが異なるため、引数と戻り値は各関数の docstring を参照してください。
すべての描画関数に一対一の準備関数があるわけではありません。

| 分類 | データ準備関数 |
| --- | --- |
| GP・回帰 | `prepare_calibration_data`、`prepare_covariance_data`、`prepare_kernel_data`、`prepare_posterior_data`、`prepare_posterior_samples_data`、`prepare_predicted_vs_actual_data`、`prepare_prediction_surface_data`、`prepare_regression_predictions`、`prepare_residuals_data` |
| 関数データ | `prepare_functional_curves_data`、`prepare_functional_map_data` |
| 分類 | `prepare_class_probability_data`、`prepare_classification_uncertainty_data`、`prepare_confusion_matrix_data`、`prepare_decision_boundary_data`、`prepare_reliability_data` |
| 探索・最適化 | `prepare_acquisition_batches_data`、`prepare_acquisition_data`、`prepare_acquisition_surface_data`、`prepare_candidate_data`、`prepare_feasibility_data`、`prepare_hypervolume_data`、`prepare_mixed_slice_data`、`prepare_optimization_history_data`、`prepare_pareto_front_data`、`prepare_partial_dependence_data`、`prepare_probability_of_feasibility_data`、`prepare_regret_data`、`prepare_study_history_data`、`prepare_trust_region_data` |
| 能動学習・実験計画 | `prepare_design_covariance_data`、`prepare_design_scores_data`、`prepare_integrated_uncertainty_data`、`prepare_learning_curve_data`、`prepare_parameter_information_data`、`prepare_parameter_uncertainty_data`、`prepare_pool_scores_data`、`prepare_uncertainty_reduction_data` |
| 発展的BO | `prepare_budget_data`、`prepare_cost_history_data`、`prepare_cost_performance_data`、`prepare_decoupled_mask_data`、`prepare_decoupled_observations_data`、`prepare_decoupled_study_data`、`prepare_fidelity_data`、`prepare_preference_comparisons_data`、`prepare_preference_probability_data`、`prepare_safety_data`、`prepare_transfer_weights_data` |
| 時系列 | `prepare_classification_forecast_data`、`prepare_decomposition_data`、`prepare_dynamic_history_data`、`prepare_dynamic_regret_data`、`prepare_evaluation_timeline_data`、`prepare_forecast_data`、`prepare_forecast_metrics_data` |
| 物理・因果・同化 | `prepare_assimilation_data`、`prepare_assimilation_uncertainty_data`、`prepare_calibration_trace_data`、`prepare_causal_graph_data`、`prepare_identifiability_data`、`prepare_intervention_effect_data`、`prepare_parameter_posterior_data`、`prepare_physics_prediction_data`、`prepare_physics_residual_data` |
| 逆問題 | `prepare_parameter_pair_data`、`prepare_posterior_predictive_data`、`prepare_smc_ess_data` |
| ベンチマーク | `prepare_anytime_data`、`prepare_benchmark_data` |

共通部品は `PlotData`、`PlotSeries`、`FieldPlotData`、`PlotStyle`、
`make_slice_grid`、`render_plot`、`render_field` です。
準備済みの PlotData / FieldPlotData は対応する renderer で再描画できます。
グリッド生成や個別の診断用ヘルパーの戻り値がすべて描画データ型になるわけではありません。

## 数値・入力の注意事項

- posterior は学習済み eval モードのモデルを利用し、入力はモデルの dtype/device に合わせます。
- 多出力では必要な出力を指定し、高次元の断面では省略座標を固定します。射影と断面は異なります。
- Gaussian interval は周辺区間です。非ガウス予測には対応するサンプル区間を選びます。
- 獲得関数の点別評価は q=1、joint batch は明示的な候補バッチを使用します。
- Pareto・hypervolume・regret は目的方向、参照点、同時刻の oracle などの契約を守ります。
- 欠測出力をゼロとみなさず、時系列の意思決定時刻と観測到着時刻を区別します。
- 安全性・因果・校正の図は仮定に依存する診断であり、物理的安全や因果の発見を保証しません。
- 準備データの系列名は `data.series` から確認できます。任意の native 設定は描画 backend に依存します。

## 実行例と設計

- [最初の GP / BO Notebook](../../examples/notebooks/01_single_task_gp.ipynb)
- [Notebook 一覧](../../examples/README.md)
- [可視化の設計・各機能の詳細](../../docs-internal/architecture/visualization-extension.md)

## 学習データと断面グリッド

`plot_posterior` は保持された元の学習データを自動取得します。
`show_observations=False` で非表示にできます。
`make_slice_grid` は元の入力空間で描画用 Tensor を生成します。

```python
plot_posterior(model, dimension=0, x_range=(0, 1), step=0.05)
plot_posterior(model, reference=candidate, candidates=candidate)
```

`plot_posterior_slices` は各入力変数の断面を Matplotlib の複数パネルに描画し、
Figure と Axes 配列を返します。各パネルの数値準備には `prepare_posterior_data` を使用します。

```python
fig, axes = plot_posterior_slices(model, reference=candidate, columns=2)
```

固定条件の断面であり、全域の感度分析ではありません。

Plotly では `plot_posterior_slices(model, backend="plotly", columns=2)` が Figure を返します。

### 複数出力の事後分布と目的間の比較

複数の出力を持つモデルでは、選択した出力ごとに平均・周辺信用区間・
観測点・候補点をまとめて描画できます。従来の整数指定はそのまま使えます。

```python
fig, axes = plot_posterior(
    model,
    output_index=[0, 1],  # "all" なら全出力
    output_names=["Strength", "Cost"],
    candidates=candidate,
    x_range=(0.0, 1.0),
    resolution=100,
    columns=2,
    figsize=(12, 4),
)
```

- `output_index` は整数、重複のない整数のリスト・タプル、または `"all"` です。
  明示した順に描画します。複数出力モデルでは省略せず指定してください。
- `output_names` は選択した出力の順序に対応する、重複のないラベルです。
- `layout="subplots"`（既定値）は出力ごとのパネルを作成します。
  Matplotlib では `(fig, axes)`（axes は常に2次元配列）、Plotly では Figure を返します。
  `columns` は最大列数、`figsize` は図全体の幅・高さ（インチ相当）です。
- `layout="overlay"` は1つの軸に重ねて描画し、従来同様に Axes または Figure を返します。
  単位や尺度が異なる目的には別々のパネルを推奨します。
- 整数指定（名前指定なし）の戻り値は従来と同じです。複数パネルは自分で
  Figure を作るため、既存の `ax` / `fig` は渡さないでください。
- 明示的な X、元の学習データ、候補点、区間設定を各出力に適用します。
  ModelListGP の自動グリッドは各出力に対応する子モデルを参照します。
  `prepare_*` 関数は単一出力の数値データを返す従来の契約を維持します。

```python
# 入力空間で目的ごとの曲線を並べる（Plotly）
fig = plot_posterior(model, output_index="all", backend="plotly")
# 同じ尺度の出力を重ねる
plot_posterior(model, output_index="all", layout="overlay")
# グループ別の曲線を出力ごとに比較する
plot_posterior(model, output_index="all", dimension=0, group_by=2)
# 入力次元 × 出力の順に断面パネルを作る
plot_posterior_slices(model, output_index="all", group_by=2)
```

`plot_posterior_slices` の overlay は入力次元ごとに全選択出力を重ねます。
複数出力の `plot_posterior_samples` は1回の同時事後サンプリングを
各出力に分けて表示するため、同じサンプル番号は同じ同時サンプルを表します。
`plot_prediction_surface` と `plot_uncertainty` も複数出力を別パネルで
表示できます（heatmap / contour / surface、overlay は非対応）。

```python
plot_posterior_samples(model, test_X, output_index="all", num_samples=5)
plot_prediction_surface(model, output_index="all", dimensions=(0, 1))
plot_uncertainty(model, output_index="all", dimensions=(0, 1))
```

入力空間での事後分布と目的空間の Pareto 集合は異なります。
3目的以上では、観測済み目的値を全ペアに投影して比較できます。

```python
plot_pareto_front(
    train_Y,
    directions=["maximize", "minimize", "maximize"],
    layout="pairwise",
    columns=2,
)
```

各パネルの Pareto 判定は表示中の2目的だけでなく、全目的と実行可能性に
基づきます。そのため2次元の投影で優越されて見えても、全次元では
Pareto 解の場合があります。予測平均から作った Pareto 集合と観測 Pareto
集合も区別してください。

### 観測Pareto解・予測Pareto解・候補点を比較する

同じ `plot_pareto_front` で、観測結果と次に評価する候補の予測位置を
目的空間で比較できます。候補は入力空間の Tensor（q × d）として渡します。

```python
plot_pareto_front(
    train_Y,
    model=model,  # eval() 済みのモデル
    candidates=candidate,
    directions=["maximize", "minimize"],
    objective_names=["Strength", "Cost"],
    candidate_interval=0.95,  # 省略時は予測平均のみ
)
```

候補点を予測平均に変換し、入力点ではなく目的値として表示します。
Gaussian posterior の場合、`candidate_interval` で両目的の周辺信用区間
（横・縦のエラーバー）を表示できます。これは目的間の相関を含む同時信用領域
でも、候補がPareto解になる確率でもありません。実測Pareto解の判定には候補を含めません。

予測Pareto集合も重ねたい場合は、評価可能な入力集合を指定します。

```python
plot_pareto_front(
    train_Y,
    model=model,
    candidates=candidate,
    prediction_X=reference_X,
    directions=["maximize", "minimize"],
    show_predicted_points=True,
    backend="plotly",
)
```

`prediction_X` の予測平均だけで非優越集合を計算し、観測Pareto集合とは独立に表示します。
これは指定した有限の入力集合における近似であり、探索空間全体の最適化や
不確実性を考慮したPareto集合推定ではありません。
候補点は予測集合にも自動では追加されません。
`show_predicted_points=True` で予測された優越点・実行不可能点も表示できます。
観測の `feasible` と予測の `predicted_feasible` はそれぞれ独立した boolean マスクです。
指定しなければ対応する全点を実行可能とみなし、制約モデルを自動評価するわけではありません。

予測値を計算済みの場合は、`candidates` の代わりに `candidate_Y`、
`prediction_X` の代わりに `predicted_Y` を渡せます。各 Tensor は行が点、列が目的です。
各列は `directions`・`objective_names`・観測値と同じ順序・単位でそろえてください。
最小化目的の符号を変換しているモデルでは、元の尺度に戻した予測値を直接渡してください。

```python
# 予測Pareto集合のみ（観測値なし）
plot_pareto_front(
    predicted_Y=predicted_Y,
    directions=["maximize", "minimize"],
)
# 3目的以上のペアワイズ比較
plot_pareto_front(
    train_Y,
    predicted_Y=predicted_Y,
    candidate_Y=candidate_Y,
    directions=["maximize", "minimize", "maximize"],
    layout="pairwise",
    columns=2,
)
```

Matplotlib・Plotly の両方に対応します。ペアワイズ表示でも、表示する2目的だけでなく
全目的の方向と各実行可能マスクでPareto判定します。
`prepare_pareto_front_data` でも同じ入力を使って1つの投影の数値データを準備できます。
複数出力の Study は自動学習に未対応のため、`study=...` で候補や予測を重ねる際は
明示的にモデルまたは計算済みの目的値を指定してください。

### 探索条件を変えた予測Paretoフロント

`prediction_X` を用意しなくても、学習済みモデルと探索範囲から
予測平均に基づく近似Paretoフロントを描画できます。

```python
plot_pareto_front(
    train_Y,
    model=model,
    candidates=candidate,
    directions=["maximize", "minimize"],
    show_predicted_front=True,
    bounds=bounds,
    resolution=100,
    observed_front_style="step",
)
```

`bounds` は入力空間の 2 × d Tensor（下限、上限）です。省略時は
モデルの `raw_train_X` の各列の最小値・最大値を使用します。
ModelListGP では各子モデルの元の学習入力を合わせた範囲を使用します。
元の入力が保持されていない場合は `bounds` を明示してください。
学習データの最小・最大は実際の探索可能範囲とは限らないため、
実験条件が決まっている場合は明示的な範囲を推奨します。

```python
# 焼成温度などを固定した場合の予測Paretoフロント
plot_pareto_front(
    train_Y,
    model=model,
    bounds=bounds,
    directions=["maximize", "minimize"],
    fixed_features={2: 0.5},
    show_predicted_front=True,
)
# 材料種別など、カテゴリ水準ごとに独立したPareto集合
plot_pareto_front(
    train_Y,
    model=model,
    bounds=bounds,
    directions=["maximize", "minimize"],
    group_by=2,
    show_predicted_front=True,
)
# 連続値で条件別に比較する場合は group_values を明示
plot_pareto_front(
    train_Y,
    model=model,
    bounds=bounds,
    directions=["maximize", "minimize"],
    group_by=1,
    group_values=[0.2, 0.5, 0.8],
)
```

各グループの判定は独立です。他のグループに優越される条件でも、
その条件内で非優越なら表示します。観測Pareto解や候補点は従来どおり
全観測・全候補から表示し、固定条件やグループで自動フィルタしません。
カテゴリ軸は robotorchan のモデルが公開する `cat_dims` と観測水準に従います。
連続値をカテゴリとして扱わず、元データを持たないネイティブ混合モデルでは
明示的な `prediction_X` を使用してください。

```python
plot_pareto_front(
    train_Y,
    model=model,
    bounds=bounds,
    directions=["maximize", "minimize"],
    input_constraint=lambda X: X[:, 0] + X[:, 1] <= 1.0,
    output_constraint=lambda Y: Y[:, 1] <= 0.8,
    sampling="sobol",
    num_samples=2048,
    seed=42,
)
```

制約は各行に対応する boolean ベクトルを返す関数です。
入力制約はモデル予測前に適用し、出力制約は予測平均に適用します。
確率的な実行可能性や等式制約を満たす点の自動探索ではありません。
自動生成された候補集合に実行可能点が存在しない場合は明示的な入力集合を
使用するか探索条件を見直してください。

- `sampling="auto"` は自由な連続変数が2個以下で総グリッド点数が
  10,000以下ならグリッド、それ以外はSobolサンプリングを選択します。
- `resolution` はグリッドの連続変数ごとの点数（既定50）です。
  `num_samples` はSobolの各グループの最大点数（既定1024）です。
  カテゴリ水準の組合せを層別化し、全ての組合せを含めます。
- 自動生成は最大10,000点/グループ、最大50グループです。
  `prediction_X` または `predicted_Y` と自動生成用の範囲・グループ引数は
  同時に指定しません。
- 自動生成時の2目的の予測フロントは既定で破線、従来の明示的な
  予測点指定は散布図を維持します。`predicted_front_style="line"` または
  `"scatter"` で変更可能です。`observed_front_style="step"` は観測点の
  階段状の優越境界を表示します。3目的以上は全次元のPareto判定を投影した
  散布図です。破線は有限点を目的値順に結んだ補助線であり、点間の実現可能性は
  保証しません。

### Automatic grids and point overlays

Use `make_slice_grid(model, dimension=0, step=0.1, fixed_features={1: 0.5})`
to construct a reusable input tensor in the original training coordinates.
Specify either `step` or `resolution`, not both. Explicit input tensors remain supported.
Automatic grids require a model exposing `raw_train_X`.

For posterior, uncertainty and acquisition fields, use `candidates` and
`show_observations=True` to overlay coordinates. The `point_mode` options are
`slice`, `near_slice` (with `slice_atol`) and `projection`. Projected points
may differ from the fixed coordinates of the displayed slice.
For three-dimensional fields, marker heights are interpolated from the displayed
field, not measured outcomes. Points outside the displayed grid are rejected.


### モデル別の入力生成

- MixedSingleTaskGP のカテゴリ軸は観測済みカテゴリのみを使用します。
  固定カテゴリの既定値は最頻値です。カテゴリ軸に step / resolution は指定できません。
- ModelListGP の事後分布・曲面・断面一括表示では output_index に対応する
  子モデルの元の学習データを参照します。子モデルが raw_train_X を保持しない場合は
  明示的な入力を使用してください。
- 獲得関数の自動グリッドは acquisition.model の raw_train_X を必要とします。
  ModelListGP などで共通の学習入力がない場合は明示的な入力を使用してください。

```python
from robotorchan.visualization import plot_prediction_surface, plot_uncertainty

plot_prediction_surface(model, dimensions=(0, 1), resolution=40)
plot_uncertainty(model, dimensions=(0, 1), resolution=40)
```


### 1次元獲得関数の観測点・候補点

```python
plot_acquisition(
    acqf,
    dimension=0,
    resolution=100,
    show_observations=True,
    candidates=candidate,
    point_mode="near_slice",
    slice_atol=0.01,
)
```

`show_observations=True` はモデルの `raw_train_X` が利用可能な場合に観測点を取得します。
明示的な `observations` が優先されます。
`point_mode="slice"` は絶対誤差 1e-8、`"near_slice"` は指定した絶対誤差で
固定座標を判定し、`"projection"` は全点を表示します。
射影した点の獲得関数値は元の座標で評価します。
従来どおり、明示的な点のみを渡し `point_mode` を省略した場合は厳密な断面一致を要求します。

複数出力の GP では `reference="best"` と `output_index` を組み合わせると、
指定出力の有限な観測値から最良点を選択できます。
`direction="minimize"` で最小化にも対応します。

## 関数データの予測と部分観測

`plot_functional_curves` には、観測値を格納した `FunctionalData` と同じグリッド・単位の予測値を渡します。
複数チャネルの場合は表示するチャネルを選択します。
事後平均が `[q, m]` のとき、同時事後分布からサンプルを生成した後で表示する候補を選びます。
予測の帯は各座標での正規近似区間で、曲線全体の同時区間ではありません。
目標値の許容幅は応答と同じ単位で指定します。

```python
import torch
from robotorchan.visualization import plot_functional_curves, plot_functional_map

ax = plot_functional_curves(
    observed,
    channel=0,
    mean=posterior.mean[0],
    variance=posterior.variance[0],
    samples=posterior.rsample(torch.Size([3]))[:, 0],
    target=target,
    tolerance=0.06,
    profiles={"Alternative": alternative},
    title="Vibration at load 0.375",
)
fig = plot_functional_map(
    partial,
    sd,
    channel=0,
    settings=loads,
    setting_label="Load fraction",
    backend="plotly",
)
```

`plot_functional_map` では、標準偏差 `sd` の形状を `[実験数, 座標数]` とし、行に対応する設定値を昇順で渡します。
点は観測マスクが真の座標です。Matplotlib の既存の軸には `render_options={"ax": ax}` で描画できます。
`examples/functional_visualization.py` では、補間、基底と係数、再構成誤差、焼成候補、実行可能な Pareto 前線も確認できます。



### Study から事後分布と獲得関数を描く

単一目的の Study では、完了した試行を使って自動で学習します。
例えば、連続変数 `x` とカテゴリ変数 `cat` を持つ `mixed_bo` の最適化後に次を実行します。

```python
from robotorchan.visualization import plot_acquisition, plot_posterior

plot_posterior(study=mixed_bo, dimension="x", group_by="cat")
plot_acquisition(study=mixed_bo, dimension="x", group_by="cat")
plot_posterior(study=mixed_bo, dimension="x", fixed_features={"cat": 1})
```

横軸は探索範囲を使用し、`x_range` で上書きできます。自動グループ化の対象は観測済みの水準です。
変数名と列番号のどちらも指定できます。モデル、獲得関数、明示グリッド `X`、描画済みデータ
`data` は `study` と併用できません。時刻付き履歴と出力別の試行は対象外です。

`study.fit()` は確認用のモデルをキャッシュし、次の観測完了時に無効化します。
`study.fit(force=True)` で再学習できます。最小化時の `study.model` は目的値の負値を予測します。
`plot_posterior(study=...)` は観測値、平均、区間を元の尺度で表示します。
`plot_acquisition(study=...)` は現在の単点獲得関数の値をそのまま表示します。

### Study の複数断面と予測曲面

`mixed_bo` では `plot_posterior_slices(study=mixed_bo, group_by="cat")` で
カテゴリごとの曲線を比較できます。グループ化した変数と固定変数は自動で横軸の候補から外れます。

連続変数 `x`、`y` とカテゴリ変数 `cat` がある場合、次のように比較できます。

```python
from robotorchan.visualization import (
    plot_posterior_slices,
    plot_prediction_surface,
    plot_uncertainty,
)

plot_posterior_slices(study=study, dimensions=["x", "y"], group_by="cat")
options = dict(study=study, dimensions=("x", "y"), fixed_features={"cat": 0})
plot_prediction_surface(**options)
plot_uncertainty(**options, statistic="std")
```

曲面の2軸には連続変数を選びます。既定では探索範囲全体を評価します。
最小化でも予測平均は元の目的値の尺度で、標準偏差と分散は非負の値で表示します。

### グループ別の断面比較

`group_by` を指定すると、同じ横軸上で固定条件ごとの曲線を比較できます。
カテゴリ変数は学習データに含まれる水準を自動取得します。

```python
from robotorchan.visualization import plot_acquisition, plot_posterior, plot_posterior_slices

plot_posterior(model, dimension=0, group_by=2)
plot_posterior_slices(model, group_by=2)
plot_acquisition(acq_func, dimension=0, group_by=2)
```

連続変数のグループ化では `group_values` を明示します。
複数変数の場合は、各グループを変数順のタプルで指定します。

```python
plot_posterior(model, dimension=0, group_by=1, group_values=[0.2, 0.5, 0.8])
plot_posterior(model, dimension=0, group_by=[1, 2], group_values=[(0.2, 0), (0.8, 1)])
```

自動グリッド生成が必要なため、明示的な `X` や準備済み `data` とは併用できません。
横軸とグループ変数は異なる必要があり、グループ変数を `fixed_features` に重複指定できません。
グループ数は最大50です。Matplotlib と Plotly の両方に対応し、
デフォルトでは同一グループの曲線・点・区間の色を揃えます。
複数パネルで `dimensions` を省略するとグループ変数は横軸候補から除外されます。

## 逆問題の事後分布と予測チェック

`plot_parameter_posterior` は各パラメータの経験累積分布を表示します。
`plot_parameter_pair` は同じ標本内のパラメータの対応を保ちます。
MCMC の `[chain, draw, parameter]` ではチェーン別に描画し、
ABC の受理標本や等重みの `[draw, parameter]` も渡せます。
チェーン内の順序は `plot_calibration_trace` で確認できます。

```python
import torch
from robotorchan import visualization as viz

draws = torch.tensor([[0.4, 1.2], [0.6, 0.8], [0.5, 0.9]])
x = torch.tensor([-0.5, 1.0])
observed = torch.tensor([0.0, 2.0])
rng = torch.Generator().manual_seed(3)
replicates = draws[:, :1] + draws[:, 1:] * x + torch.randn(3, 2, generator=rng)
joint = viz.prepare_parameter_pair_data(draws, parameters=(0, 1))
check = viz.prepare_posterior_predictive_data(replicates, observed, coordinates=x)
ax = viz.plot_parameter_pair(data=joint)
fig = viz.plot_posterior_predictive(data=check, backend="plotly")
```

この例は形状の確認用です。予測チェックには観測ノイズを含む等重みの再現観測
`[draw, m]` または `[chain, draw, m]` を渡します。欠測値は観測側で NaN とします。
既定の帯は座標ごとの中央 90% 区間です。観測点が一つなら分位点をマーカーで表示します。
描画関数は推論やシミュレーションを実行しません。

`sample_inverse_smc` の戻り値 `result` は重み付きです。
`viz.plot_parameter_posterior(result)` と `viz.plot_parameter_pair(result, bins=24)`
に結果全体を渡してください。後者の色は各セルの確率質量です。粒子だけを渡すと重みが失われます。
`viz.plot_smc_ess(result)` は逆温度ごとの再標本化前の有効サンプルサイズと再標本化の時点を示します。


### Study の探索診断と制約可視化

```python
plot_optimization_history(study=study)
plot_regret(study=study, optimum=known_optimum)
plot_acquisition_surface(study=study, dimensions=("x", "y"))
plot_candidates(study=study, dimensions=("x", "y"))
plot_feasibility(study=study, dimensions=("x", "y"))
plot_probability_of_feasibility(probability, study=study, dimensions=("x", "y"))
```

Regret は観測目的値に基づくため、ノイズのある場合は真の regret と区別する。
制約可視化では省略する次元の固定値を指定する。確率的な実行可能性は明示的な確率関数を必要とする。
単一 TuRBO の Study では `plot_trust_region(study=study)` も利用できる。
現在のStrategyの領域を表示するものであり、描画による領域更新やStudyのtellによるTuRBO状態の自動更新は行わない。


### Study の複数出力と fidelity 比較

Decoupled Study の完了試行から、指定した目的出力がすべて観測された行だけを抽出する。
目的方向と hypervolume の参照点は明示する。異なる試行間の補完や時刻付き履歴の暗黙の整列は行わない。

```python
plot_pareto_front(
    study=study,
    objective_names=("strength", "cost"),
    directions=("maximize", "minimize"),
)
plot_hypervolume(
    study=study,
    objective_names=("strength", "cost"),
    directions=("maximize", "minimize"),
    reference_point=torch.tensor([0.0, 100.0]),
)
plot_fidelity(
    study=scalar_study,
    dimension="x",
    fidelity_dim="fidelity",
    fidelities=[0.2, 0.5, 1.0],
)
```

Fidelity 比較は学習可能な単一目的 Study を対象とし、fidelity 次元と水準を明示する。

### Study のバッチ情報

`ask_batch(q=3)` で生成した候補には共通の `batch_id` と、0始まりの
`batch_index`、生成時の `batch_size` が記録されます。`ask()` はサイズ1です。
評価順序や失敗によって所属は変化しません。`trials_dataframe()` はバッチ情報が
存在する場合に3列を追加します。JSON履歴保存・復元でも情報を保持し、旧形式の
履歴や所属未指定の外部観測は不明のまま扱います。

#### バッチ単位の履歴と Regret

```python
plot_optimization_history(study=study, group_by="batch", show_mean=True)
plot_regret(study=study, group_by="batch", optimum=1.0, kind="simple")
plot_regret(study=study, group_by="batch", optimum=1.0, kind="cumulative")
```

横軸は候補生成時のバッチIDです。既定の `group_by="trial"` は従来の試行番号を
使用します。バッチ内の完了観測を散布図で表示し、平均は任意で追加できます。
未完了・失敗試行は集計せず、全件未完了または失敗のバッチは表示しません。
非同期評価では結果到着順ではなく生成順に集計した事後的な履歴になります。
累積Regretは各完了観測の差を合計し、バッチ平均にはしません。既知の最適値を
指定してください。バッチ所属が不明な完了試行や時刻付き履歴は対象外です。

### Study の実行制御

```python
from robotorchan.study import PatienceStopping, TargetStopping

study.optimize(
    objective,
    n_trials=100,
    timeout=3600,
    stopping=[PatienceStopping(10, min_delta=0.001), TargetStopping(0.95)],
)
print(study.stop_reason)
```

`stop()` は実行中のコールバックなどから停止を要求します。時間制限は秒単位で、
実行中の評価を強制中断しません。終了理由は `n_trials`、`max_evaluations`、
`initialization_incomplete`、`requested`、`timeout`、`criterion`、`error` のいずれかです。終了条件はコールバックの後にORで評価します。
Patienceは完了観測のみを数え、過去の復元履歴も使用します。目標値は元の目的関数
スケールで指定します。独自の条件は `(study, trial) -> bool` の関数で指定できます。

`study.optimize(objective, n_trials=50, q=4)` は共同候補生成を行い、各候補を順次評価します。
`n_trials` は初期化を除くモデルベース反復数です（この例では最大200候補に初期点を追加）。
総評価数を制限するには `max_evaluations` を指定し、最終バッチは残りの予算に合わせて縮小します。
詳細は [Study実行制御ガイド](study_optimization_control.md#4-bo反復回数と実験予算) を参照してください。
停止要求・時間制限・早期終了条件はバッチ境界で適用し、進行中のバッチは完了させます。
未処理の例外が発生した場合は残りの実行中試行をFAILにして例外を再送出します。
並列評価はこのAPIでは行いません。

### 獲得関数のスケジュール

```python
from botorch.acquisition import qUpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement
from robotorchan.study import AcquisitionSchedule, AcquisitionStage, create_study

study = create_study(
    search_space={"x": (0.0, 1.0)},
    acquisition_schedule=[
        AcquisitionStage(0, qUpperConfidenceBound, {"beta": 4.0}),
        AcquisitionStage(10, qUpperConfidenceBound, {"beta": 0.5}),
        AcquisitionStage(30, qLogExpectedImprovement),
    ],
)
```

閾値は完了観測数です。初期探索は従来どおり優先されます。ステージのkwargsは
既定のkwargsを置換します。バッチ内では同じ獲得関数を使用し、次の候補生成時に
再判定します。履歴復元時には同じスケジュールを明示的に渡してください。

Schedules also accept lists of stages or rules directly. The explicit schedule
objects remain supported. Adaptive rules can specify acquisition arguments
without constructing an intermediate stage.

```python
from botorch.acquisition import qUpperConfidenceBound
from robotorchan.study import AdaptiveAcquisitionRule, StagnationCondition, create_study

study = create_study(
    search_space={"x": (0.0, 1.0)},
    adaptive_schedule=[
        AdaptiveAcquisitionRule(
            condition=StagnationCondition(patience=10),
            acquisition=qUpperConfidenceBound,
            acquisition_kwargs={"beta": 4.0},
        )
    ],
)
```

### Study の候補生成履歴

`study.generation_dataframe()` は候補生成時のモデル、獲得関数、Optimizer、
再学習方式（initial/full/condition/reuse）と獲得関数の選択元を返します。
外部観測や旧履歴の不明な情報は補完しません。JSON履歴には生成情報を保存しますが、
任意のスケジュール関数やモデル状態は保存しません。

```python
from robotorchan.visualization import plot_schedule_history

plot_schedule_history(study=study, component="acquisition")
plot_schedule_history(study=study, component="fit", backend="plotly")
```

`plot_schedule_history` は記録済みのスケジュール履歴を描画します。
`prepare_schedule_history_data` は描画前の `PlotData` を返します。
横軸は候補生成時の試行番号、縦軸は凡例に対応するカテゴリ番号です。
未記録の情報は表示せず、モデルの再学習も行いません。
