# Capability-aware workflow

robotorchan は、モデル数を増やすだけでなく、問題要件と実装能力を明示的に対応付けるための capability-aware layer を提供します。

## 公開APIの利用経路と役割

公開されているすべてのクラスや関数を一度に覚える必要はありません。
基本経路、専門経路、構成・検証の補助APIを区別します。
この分類は利用目的であり、安定性の保証や experimental 指定ではありません。

| 名前空間 | 主な役割・入口 |
| --- | --- |
| robotorchan | パッケージ情報。モデルなどは各名前空間から import |
| models | GP・非GP・分類モデルの直接生成、学習、posterior |
| acquisition | 独自AL・制約・情報量などの獲得関数、構成 builder |
| optim | 通常の optimize_acqf、専用 optimizer、状態付き SearchStrategy |
| study | 型付き探索空間とスカラー目的の反復試行管理 |
| objectives | リスク尺度・目的値集約 |
| uncertainty | 候補周辺の入力摂動・ロバストBO用シナリオ |
| uq | 明示した入力分布の伝播、求積、閾値リスク、目的指向AL |
| sensitivity | 局所微分、DGSM、Sobol、Morris、Shapley、分布ベースの感度 |
| visualization | 予測・獲得関数・履歴の可視化、データ準備と描画 |
| configuration | 対応する部品のversion付きdescriptor、検証・生成 |
| semantics | 観測、目的、制約、分類確率の意味付け |
| reduction | 入出力次元削減の部品 |
| causal | 因果グラフ、構造方程式、介入探索 |
| temporal | 時間カーネル、予測、逐次更新、動的意思決定の部品 |
| physics | 平均関数、カーネル、物理制約、校正、同化などの部品 |
| workflow | 問題要件、適合判定、構成推薦、予算 |
| benchmarks | 実験プロトコル、性能評価、比較、レポート |

通常のGP・BOでは [Quickstart](getting_started/quickstart.md) を、
個別の探索契約は [Optimization guides](optimization/README.md) を参照してください。
UQ・感度分析は [UQ実装ガイド](guide/34_uncertainty_quantification.md) と
[感度分析実装ガイド](guide/35_sensitivity_analysis.md)、描画は
[可視化ガイド](guide/visualization.md) を参照してください。
`uncertainty` の摂動生成と `uq` の分布伝播、構造的なFactory対応と
`configuration` のdescriptor対応はそれぞれ別の契約です。
専門的な問題でも、既存モデル・獲得関数・optimizerを組み合わせられる場合は
専用のフレームワークを作る必要はありません。

### 直接生成と Factory の使い分け

- 手法が既知の場合はモデル・獲得関数のクラスを直接生成する。
  BoTorch 標準獲得関数は BoTorch から import する。
- 物理座標変換や校正情報量など、複数部品の実際の構成処理を行う
  make_* 関数は直接利用する。関数というだけで省略可能とは限らない。
- 設定ファイルや比較実験では create_model / create_acquisition の名前解決を利用する。
  これらは元のコンストラクタを呼ぶもので、学習や必要引数を暗黙に補わない。
- optimizer の名前切替は optimize_acqf が担う。状態を持つ探索には
  SearchStrategy、評価マスクなど別契約を持つ探索には専用APIを使う。
- Study や ProblemSpec は反復管理・適合判定を必要とする場合の入口であり、
  通常のモデル生成や候補最適化の必須前処理ではない。

名前空間の公開 export、モデル coverage、既存 registry を正本とし、
利用経路の表からサポート状況や理論の成熟度を一律に推定しないでください。

## 流れ

ProblemSpec → Component selection → Workflow compatibility → Recommendation → Explicit factory construction / Study

ProblemSpec は問題の構造を宣言します。モデル名を直接指定する設定ではありません。

    from robotorchan.models import InputType
    from robotorchan.workflow import (
        ProblemPurpose,
        ProblemSpec,
        recommend_compatible_workflows,
    )

    spec = ProblemSpec(
        purpose=ProblemPurpose.BAYESIAN_OPTIMIZATION,
        input_type=InputType.MIXED,
        high_dimensional=True,
    )
    recommendations = recommend_compatible_workflows(spec)

## ProblemSpec の意味

- input_type: continuous / mixed
- task_type: single-task / multi-task
- output_type: single-output / multi-output
- objective_type: BO における single-objective / multi-objective
- multi_fidelity: fidelity 構造の有無
- structured_output: structured posterior を必要とするか
- high_dimensional: 高次元向け戦略を必要とするか
- robust: robustness strategy を必要とするか
- preference: pairwise preference observation を使うか
- q: 同時に評価する候補数。1以上
- constrained: BOで未知の出力制約を宣言するか
- candidate_constrained: 既知の候補入力制約を宣言するか
- observation_kind: regression / binary / multiclass / ordinal

q と constrained は ProblemSpec の契約として保持します。Active Learning / Bayesian Optimization の acquisition metadata と Recommendation が q、制約、目的数を照合します。

output_type, objective_type, task_type は別概念です。Active Learning の multi-output を multi-objective BO として扱いません。BO で objective_type=multi を指定する場合は output_type=multi が必須です。単目的 BO では multi-output posterior を scalarizing objective で単一目的へ写像する構成も扱えます。

## Selector

select_compatible_models() は registry metadata に基づく構造的なフィルタです。モデル名の文字列解析によって capability を推測しません。evaluate_models() を使うと、不適合モデルについて理由も取得できます。

## Recommendation

recommend_compatible_workflows() は互換候補を返しますが、モデル性能のランキングや「最良モデル」の判定は行いません。

Active Learning では robotorchan の acquisition registry と model-acquisition compatibility を組み合わせます。multi-output 問題では single-output 限定 acquisition を除外します。

Bayesian Optimization では BoTorch 標準 acquisition を robotorchan 側で再実装しません。代表的な BoTorch-native acquisition を metadata-only entry として registry に保持し、objective_type、output_type、constrained、q、ensemble posterior、fantasy-model requirement を Recommendation で照合します。実際の acquisition 実装は BoTorch のクラスを使用します。q 系の Monte Carlo acquisition は posterior mean / variance だけでなく posterior sample を利用するため、registry でも posterior_samples requirement として明示します。モデル側にも supports_posterior_samples capability を持たせ、model-acquisition compatibility でこの契約を検証します。

## Benchmark

robotorchan.benchmarks.capability は予測精度 benchmark ではなく、capability engine の整合性を検証するための構造 benchmark です。registry 全体に対して ProblemSpec のフィルタと Recommendation が一貫していることを確認します。

モデル自体の予測性能や BO performance benchmark とは目的を分離しています。

## Source of truth

モデル capability の内部 source of truth は `MODEL_REGISTRY`、Acquisition metadata の内部
source of truth は `ACQUISITION_REGISTRY` です。利用者は内部dictへ直接依存せず、
`robotorchan.models.get_model_registry_entry()` と
`robotorchan.acquisition.get_acquisition_registry_entry()` からimmutable metadataを取得します。
`docs/model_coverage.json` はmodel registryから生成されます。

新しいモデルや acquisition を追加するときは、実装だけでなく対応する capability metadata と contract test も更新してください。


## Runtime validation

Capability metadata describes structural support. It is not a model-wide claim that every
compatible workflow has been executed end to end. Representative executable coverage is tracked by executable tests and benchmark harnesses rather
than a point-in-time development matrix.

When extending the library, keep these layers distinct:

- registry capability: the model or acquisition exposes the required structural behavior;
- compatibility: the model and acquisition contracts are not known to conflict;
- runtime validation: a representative executable workflow has been tested;
- benchmark evidence: comparative quality or performance has been measured.

Do not infer runtime validation or benchmark superiority from registry membership alone.

## Component selection

Use `evaluate_components(spec)` to inspect every factory-visible model,
acquisition, optimizer and search strategy. Results are independent component
checks, not compatible workflow tuples or performance rankings. Status values
are compatible, incompatible, conditional and unknown. Unknown means metadata
is missing; conditional means runtime or cross-component checks are required.
`ProblemSpec.observation_kind` distinguishes regression, binary, multiclass and
ordinal observations. `candidate_constrained` is separate from outcome
constraints (`constrained`). Model-only selection uses the regression registry by default and classification
registry IDs for binary, multiclass and ordinal problems. Both selectors share
structural checks. Recommendation accepts these registry IDs for static
model/acquisition checks; full four-component compatibility is available through check_compatibility().


Unrecognized names without reliable metadata remain unknown. Generic
wrappers with known constructor-dependent contracts are conditional. This is not
an assertion that the implementation is unsupported. Acquisition limitations
are included in conditional selection reasons.

Specialized constructors are also classified when their contracts are known:
BOCS and COMBO require binary design coordinates; RGPE requires scalar Gaussian
source/target models; causal surrogates require intervention data and a known
DAG. SCMs are not native BoTorch models. Calibrated classifiers and generic
classification ensembles require checks of the supplied base estimator or
members. These entries are conditional, not automatically recommended.

Classifier feasibility adapters are evaluated separately from single-model
acquisition metadata. ClassificationProbabilityAcquisition is scalar and q=1;
FeasibilityWeightedAcquisition requires both an objective acquisition and a
classifier feasibility adapter, inherits the wrapped acquisition's q and
objective limits, and rejects pending candidates and joint fantasization.
The product reduction assumes independent feasibility probabilities.

Additional native acquisition contracts cover analytic constrained EI, posterior
standard deviation, and negative integrated posterior variance when exposed by
the installed BoTorch version. The latter requires fantasy conditioning and
integration points. HeterogeneousModel remains conditional on its members.
To inspect remaining unknown factory names and counts, run:

```bash
pytest -s tests/workflow/test_component_selection.py -k report_remaining_unknown
```

The final inventory gate requires every factory name to have an explicit
static decision or a constructor-dependent condition. Native projection,
scalarization, feasibility, probability of improvement, confidence bounds,
pairwise variance and lower-bound entropy acquisitions are included. This
is not a guarantee of runtime compatibility or a count of unique classes.
Unrecognized external names still return UNKNOWN.


### Integrated workflow compatibility

`check_compatibility(spec, model=..., acquisition=..., optimizer=...,
search_strategy=...)` combines the component checks with registered posterior
and one-shot optimizer contracts. Reasons describe rejection; conditions
describe unresolved runtime requirements. It does not fit or construct models.

`recommend(spec, model=..., acquisition=..., optimizer="botorch")` returns
unranked candidates with the compatibility result. Explicit choices are not
silently replaced. The default optimizer is BoTorch, not a performance ranking.
An empty result means no candidate passed these checks. Use the compatibility
function to diagnose an explicitly rejected combination.


Explicit model class names and special acquisition names are preserved even
when only one component is specified. Automatic enumeration uses registered
models and acquisitions. When a strategy is specified without an optimizer,
the strategy owns optimization; no dispatcher default is injected. Explicit
optimizer choices are accepted only for matching BoTorch strategy paths or
the continuous TuRBO dispatcher interface.


Use `optimizer="auto"` or `search_strategy="auto"` to enumerate the respective
factory inventory, rather than silently choosing a backend. Results remain
unranked and conditional; explicit names are preserved. Both auto options
enumerate their combinations, so specify a model and acquisition to limit
the result size. Dedicated causal surrogates require their own workflow
or native model extraction; vector NSGA-II is not a scalar acquisition backend.


Explicit `model="auto"` and `acquisition="auto"` include all factory names,
including special conditional components. Omitted names retain the registered
default inventory. Class names and registry IDs may refer to the same class.
`WorkflowRecommendation.required_arguments()` inspects the original
constructor or optimizer signature on demand, without constructing a model.
It lists required named parameters for the canonical call, not their values
or conditional kwargs. Scalar dispatch reports `acq_function`, `bounds`, and `q`;
`variable_space` may supply the domain instead of `bounds`. None means
signature inspection is unavailable. Runtime conditions still apply.


Integration tests exercise recommendations through the original factories,
explicit fit calls, acquisition construction and candidate generation for
single-objective, multi-objective, outcome-constrained, mixed candidate-constrained,
binary, multiclass and ordinal problems. These are smoke tests, not performance
benchmarks or exhaustive validation of every conditional combination.


### Study integration

型付き探索空間は `Continuous`、`Integer`、`Categorical` で定義できます。`SearchSpace.resolve_variable_space()` の結果を `ProblemSpec.from_variable_space(purpose=..., variable_space=...)` に渡すと、既存の continuous / mixed capability 区分を導出します。この区分は離散候補空間の有無を表す粗い分類で、整数のみの場合にも mixed となります。Study の既定 GP 選択はカテゴリの有無に基づきます。明示的に cat_dims を受け取るモデル・Builderには、探索空間のカテゴリ列を自動供給し、明示指定がある場合は一致を検証します。整数列は自動的にカテゴリ列へ変換しません。Recommendation は明示したモデル選択として扱い、特殊モデル固有の引数は引き続き必要です。[混合変数の探索空間](optimization/mixed-variable-space.md)も参照してください。


The existing scalar-objective Study accepts exact model and acquisition factory
names as well as the original callable constructors. Names are resolved at
Study construction, before initial trials; training remains in the existing
candidate generation loop. This does not extend Study to vector observations
or classification active learning.

```python
from robotorchan.study import create_study

study = create_study(
    search_space={"x": (0.0, 1.0)},
    model="SingleTaskGP",
    acquisition="qLogExpectedImprovement",
    optimizer="sobol",
)
for _ in range(5):
    trial = study.ask()
    study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
```


Study also accepts canonical SearchStrategy names through its existing optimizer
argument. For example, `optimizer="SobolSearchStrategy"` with
`optimizer_kwargs={"num_samples": 32}` constructs the original strategy once
using Study bounds. An existing strategy instance remains valid. Scalar
dispatcher names use the optimizer factory; specialist APIs with different
signatures or vector results are not accepted as Study optimizer names.
The existing restrictions on strategy instances (mixed domains, constraints,
and context-fixed proposals) still apply.


A selected `WorkflowRecommendation` can be supplied to `create_study` using
`recommendation=selection` instead of explicit model, acquisition and optimizer
names. Study rechecks the scalar regression BO contract for its domain and
candidate constraints at construction. This is a q=1 static check, not a
guarantee for later batch sizes or constructor arguments. Supply required
method-specific kwargs explicitly. Recommendations specifying both an optimizer
and a search strategy are rejected rather than silently dropping either.


The existing single-objective benchmark callback also accepts factory names:

```python
from robotorchan.benchmarks.botorch_strategy import make_botorch_gp_strategy

strategy = make_botorch_gp_strategy(
    model_factory="SingleTaskGP",
    acquisition="qLogExpectedImprovement",
    optimizer="sobol",
    raw_samples=64,
)
```

Named models use their existing fit method. The original callable model factory
retains native exact GP fitting, and the legacy acquisition names and default
native optimizer remain supported. This callback remains restricted to
unconstrained continuous scalar regression BO; other benchmark paths are unchanged.


Study is in-memory; benchmark checkpoint/storage is a separate API.
To resume from historical observations, construct a Study with the same
explicit component configuration (or selected recommendation) and pass
`initial_trials=previous_study.trials`. Trial IDs, states and observations
are retained, including running and waiting trials. The next model fit uses
completed observations only. This is history restoration, not a persistent
storage backend or exact RNG/strategy checkpoint. The caller must retain the
configuration and history externally. Historical joint-batch feasibility
cannot be reconstructed from individual trial records and is not rechecked;
parameter bounds and discrete domains are validated.


### Study and benchmark integration boundary

The Study integration tests cover selected recommendations with either a scalar
dispatcher or a named Sobol search strategy, minimization, model-based q-batch
proposals, trial history restoration and continued optimization. The benchmark
integration test exercises the named model/acquisition/optimizer path with q=2.
These are representative runtime contracts, not exhaustive cross-product tests.
Persistent Study storage, exact checkpoint replay and specialized multi-output,
classification or causal Study loops are outside this integration boundary.


## 統一Factoryによる候補提案

Factoryは既存クラスまたはBuilderを生成入口として利用し、学習や候補提案を暗黙に実行しません。
BoTorchとの親和性を重視しますが、APIの形式的一致ではなく手法の性質、数学的な正当性、
使いやすさ、組み合わせやすさ、保守性を基準に選びます。モデルと獲得関数のBuilderは、
主要手法の生成入口か、構成機能か、補助処理かを区別します。
命名だけのために新規クラスや仲介関数を増やさず、既存の命名にも合理性があれば維持します。

```python
import torch
from robotorchan.models import create_model, list_models
from robotorchan.acquisition import create_acquisition, list_acquisitions
from robotorchan.optim import create_optimizer, list_optimizers

X = torch.linspace(0.1, 0.9, 6, dtype=torch.double).unsqueeze(-1)
Y = -((X - 0.6) ** 2)
bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
model = create_model("SingleTaskGP", X, Y)
model.fit()
acq = create_acquisition("qLogExpectedImprovement", model=model, best_f=Y.max())
optimize = create_optimizer("sobol", raw_samples=64, seed=17)
candidates, values = optimize(acq, bounds, q=2)
```

文字列には公開Factoryの一覧にある名前を使います。従来のクラスを直接
importして構築する方法も引き続き利用できます。Optimizer Factoryは
呼び出し可能な最適化関数を返します。Search Strategy Factoryは
状態を保持し得る既存のStrategyインスタンスを返す点が異なります。

## 問題設定から構成を選ぶ

```python
from robotorchan.workflow import ProblemSpec, evaluate_components, recommend
from robotorchan.study import create_study

spec = ProblemSpec(purpose="bayesian_optimization", q=2)
inventory = evaluate_components(spec)
(selection,) = recommend(
    spec,
    model="SingleTaskGP",
    acquisition="qLogExpectedImprovement",
    optimizer="sobol",
)
print(selection.compatibility)
print(selection.required_arguments())
study = create_study(
    search_space={"x": (0.0, 1.0)},
    recommendation=selection,
    optimizer_kwargs={"raw_samples": 64, "seed": 17},
    seed=17,
)
study.optimize(lambda trial: -((trial.params["x"] - 0.6) ** 2), n_trials=0)  # 初期観測のみ
for trial in study.ask_batch(2):
    study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
```

判定は compatible / conditional / incompatible / unknown の4種類です。
conditional は追加の引数やposterior等の条件が残ることを示します。
recommend は性能順位ではなく静的な適合候補を返します。
Studyは単目的のスカラー観測を対象とし、すべてのFactory構成を
そのままStudyへ渡せるわけではありません。

実装構造については[Guide](guide/13_model_selection.md)を参照してください。


## 公開APIリファレンス

| 公開モジュール | API | 戻り値・役割 |
|---|---|---|
| robotorchan.models | `list_models()`, `get_model_class(name)`, `create_model(name_or_callable, *args, **kwargs)` | 公開名一覧、元のクラス、未学習のモデル |
| robotorchan.acquisition | `list_acquisitions()`, `get_acquisition_class(name)`, `create_acquisition(name_or_callable, *args, **kwargs)` | 公開名一覧、元のクラス、獲得関数 |
| robotorchan.optim | `list_optimizers()`, `create_optimizer(name_or_callable, **kwargs)` | 公開名一覧、設定済みCallable |
| robotorchan.optim | `list_search_strategies()`, `create_search_strategy(name_or_callable, *args, **kwargs)` | 公開名一覧、元のStrategyインスタンス |
| robotorchan.workflow | `ProblemSpec`, `evaluate_components(spec)` | 問題要件、個別コンポーネントの判定 |
| robotorchan.workflow | `check_compatibility(spec, model=..., acquisition=..., optimizer=..., search_strategy=...)` | WorkflowCompatibility |
| robotorchan.workflow | `recommend(spec, ...)` | WorkflowRecommendationの候補集合 |
| robotorchan.study | `create_study(..., recommendation=..., initial_trials=...)` | スカラー目的のStudy |

Factoryの識別子は位置引数で渡します。モデル固有の引数は元のコンストラクタへ渡されます。
公開名一覧には登録IDとクラス名の両方が含まれる場合があります。
`list_models(include_builders=True)` と `list_acquisitions(include_builders=True)` は
Factoryで利用可能なBuilderの正式識別子も含めます。既定の一覧と `get_*_class` はクラス専用です。
例: `DynamicGP`、`TemporalWeightedGP`、`ColaBO`、`PiBO`、`ForecastLogEI`。
Builderの従来の make_* 名は互換指定および直接呼出し用として維持します。
`list_model_builders(canonical=True)` / `list_acquisition_builders(canonical=True)` は正式識別子を返します。
Builder metadata の public_name が正式識別子、name が実装関数名です。
同じ実装を一覧に二重掲載せず、正式識別子と実装関数名は同じCallableに解決します。
`get_model_constructor(name)` / `get_acquisition_constructor(name)` は元のクラスまたは
Builderを返すため、引数シグネチャの確認や独自の実行フローで再利用できます。
Factory、Study、Recommendationの引数検査はこの同じ解決処理を使用します。
`evaluate_components` と `recommend(..., model="auto", acquisition="auto")` はBuilderも対象にします。
Builderの適合性は引数依存であり、conditionalは実行保証を意味しません。
Studyが自動的に供給する引数以外は利用者が明示し、専用の複合評価契約は専用APIを使います。
`required_arguments()` は必要な引数名を調べるもので、値を自動決定しません。
専用の因果・安全・多目的ベクトル探索などは固有APIの契約を維持します。

## 実行可能なNotebook

- [62: 個別Factory](../examples/notebooks/62_unified_factories.ipynb)
- [63: Capability・Recommendation](../examples/notebooks/63_capability_recommendation.ipynb)
- [64: Study・Ask-and-Tell・Benchmark](../benchmarks/notebooks/unified_study.ipynb)

Notebook 64のDataFrame出力には `dataframe` extraが必要です。
`pip install -e ".[examples,dataframe]"` で実行環境を準備できます。


## Temporal model builders and acquisitions

時系列の意思決定では既存の `ProblemSpec` に `temporal=True` を指定します。
通常の BO・AL（既定値 `False`）の推薦からは時系列専用獲得関数・Optimizer を除外します。
時系列の非分離評価では既定の推薦経路が `optimize_acqf_at_time` を選択します。
時刻座標・到着済み観測・予測 Context などは実行時に明示し、静的な判定は実行可能性を保証しません。
直接の Factory 呼び出しと通常の Study の契約は変更しません。

`deadline_aware=True` は到着期限を考慮する時系列部分測定を要求する場合に指定します。
`temporal=True` と `decoupled=True` が必要です。通常の `masked_pending` だけでは期限契約を意味しません。
時系列意思決定の推薦では時刻固定を保証する専用 Optimizer を選びます。
通常の獲得関数も時刻固定 Optimizer と組み合わせられますが、観測の到着条件は実行時に確認します。
多忠実度の `ModelListGP` は子モデル構成を確認する条件付き候補です。

`fidelity_granularity` は時系列部分測定の忠実度指定単位を表します。
`"batch"` はバッチ共通、`"candidate"` は候補別、`"output"` は出力別です。
未指定では従来の推薦動作を維持します。

`forecast_context=True` は予測シナリオによる効用集約を要求します。
現在の一般推薦経路では `ForecastAwareAcquisition` を条件付きで選択し、
内部獲得関数、シナリオ確率、固定座標、全シナリオの候補制約を呼出側で検証します。
期限付き部分測定との同時指定はこの一般推薦経路では未検証です。

モデルクラスと履歴依存Builderを区別する。list_models / get_model_class はクラス専用、
list_model_builders / get_model_builder はBuilder専用であり、create_model は両方を生成できる。
get_model_builder_registry_entry は robotorchan.models.factory から取得する不変の
メタデータで、入力・出力・履歴契約と制約、関連資料を返す。通常のModelCapabilitiesを
Builderの全構成に固定的に割り当てない。

| Builder | 契約 |
|---|---|
| DynamicGP (make_dynamic_gp) | 判断時刻までの到着済み単一出力。cat_dimsによりMixed GP。既定で時間OU |
| make_dynamic_model_list | 到着済み独立回帰出力 |
| make_temporal_decoupled_model | 出力別に解決済みの回帰履歴、明示した忠実度・カテゴリ |
| make_temporal_heterogeneous_model | 出力別に解決済みの回帰・二値・多クラス・順序観測 |
| make_temporal_binary_graph_gp | 到着済み履歴、連続時刻と二値操作 |
| make_temporal_ski_gp | 明示した時間格子。呼出側で観測を選別 |
| TemporalSVGP (make_temporal_svgp) | 誘導点数、Mixedは既定で誘導行固定、呼出側で観測を選別 |
| TemporalMultioutputSVGP (make_temporal_multioutput_svgp) | 独立出力の誘導点近似、Mixedは既定で誘導行固定 |
| TemporalLocalGP (make_temporal_local_gp) | 中心時刻・近傍行数・cutoff、cat_dimsでMixed GP |
| make_temporal_weighted_gp | 既知観測分散を用いた時間割引 |
| make_multioutput_streaming_gp | 評価モードの学習済みSVGPからの変換 |

判断時刻による到着フィルタはDynamic系・出力別履歴系の契約であり、
SKI・SVGP・Local・Weighted系に暗黙の到着管理を追加しない。時間割引と物理観測分散、
時間窓と到着判定は区別する。ModelListの子モデルは個別にfitする。
クラスを指定して生成する場合も元のコンストラクタ・posterior契約を維持する。

Temporal獲得関数はcreate_acquisitionで元のクラスを生成する。
Forecast / Robust / Cost-awareはラップされた獲得関数の制約を継承する。
静的Component Selectionは実行可能性の必要条件を示すが、全組合せを保証しない。
時間・Context・到着・部分測定の契約は専用の探索APIと合わせて使用する。
実行可能な利用例と詳細設定は[Notebook 91](../examples/notebooks/91_temporal_factory.ipynb)、
低層APIの詳細は[Dynamic BOガイド](guide/dynamic_bo.md)を参照。


### Temporal acquisition builders

list_acquisition_builders / get_acquisition_builder は構築関数専用の検索API。
get_acquisition_builder_registry_entry は引数依存の構築契約を返す。
create_acquisition には以下のBuilder名も渡せる。

| Builder | 主な条件 |
|---|---|
| make_dynamic_acquisition | scalar UCB / LogEI、qに応じたanalytic / MC |
| make_forecast_logei | シナリオ別の予測基準値、共通の実行可能参照候補 |
| make_temporal_logehvi | 同一目標時刻の予測Pareto集合、目的・制約出力の指定 |
| make_forecast_logehvi | シナリオ別の予測Pareto集合、共通参照点 |
| make_temporal_classification_acquisition | 分類モデル、method、q、必要な確率サンプル |

LogEIではbest_fとreference_Xのいずれか一方のみ指定する。
分類BALDではクラス数のq乗が256以下である必要があり、
latent straddleは二値分類用である。
詳細な実行例は[Notebook 91](../examples/notebooks/91_temporal_factory.ipynb)、
[Notebook 83](../examples/notebooks/83_dynamic_multiobjective.ipynb)、
[Notebook 87](../examples/notebooks/87_temporal_contextual_bo_al.ipynb)を参照。


### Temporal optimizer and model proposal factories

`create_optimizer` は以下の時系列専用探索関数を元のシグネチャと戻り値のまま設定する。
`list_temporal_optimizers` と `get_temporal_optimizer_registry_entry` は
`robotorchan.optim.factory` から利用でき、入出力契約・最大q・適用限界を調べられる。
max_q=None は一律の上限がないという意味であり、獲得関数や探索予算による制約は残る。

| Optimizer | 探索契約・戻り値 |
|---|---|
| optimize_acqf_at_time | 時刻・Context固定、候補と値 |
| optimize_temporal_alternating | 混合変数の交互探索、q=1、SearchResult |
| optimize_temporal_discrete | 有限離散候補の順序付きバッチ、候補と値 |
| optimize_temporal_hamming | 離散局所探索、q=1、SearchResult |
| optimize_temporal_safe_acqf | 全予測シナリオの安全性を確認、候補と値 |
| optimize_temporal_decoupled | バッチ共通忠実度、候補・マスク・値・費用 |
| optimize_temporal_mixed_fidelity | 候補別忠実度、候補・マスク・値・予約費用 |
| optimize_temporal_output_fidelity | 出力別忠実度、共有候補・マスク・忠実度・値・予約費用 |

費用付き探索は予算を消費しない。実験開始前に予約し、到着後に精算する。
期限後に到着する測定も費用を負担する。出力別忠実度では未測定出力の忠実度はNaNで、
候補制約は展開された評価行に適用される。Interpoint制約は非対応。

`create_model_proposal` / `list_model_proposals` は robotorchan.optim から利用できる。
獲得関数を受け取る通常のOptimizer・SearchStrategyとは区別する。
`get_model_proposal_registry_entry` は robotorchan.optim.factory にあり、
モデル・候補・状態管理の契約を返す。

- select_dynamic_thompson_candidates: スカラー共同事後分布から同一時刻の有限候補を選択。
  候補の合法性は呼出側で保証し、乱数シードも呼出側で管理する。
- propose_dynamic_multi_region: 信頼領域単位のバッチと同一時刻の改善基準を返す。
  DynamicMultiRegionState の予約・完了・再起動は明示的に実行する。
  単一領域にも適用可能だが、既存の run_dynamic_bo の挙動を置き換えない。

これらの専用APIを通常のStudyに自動接続するものではない。
モデル提案の実行例は[Notebook 91](../examples/notebooks/91_temporal_factory.ipynb)、
信頼領域の連続運用は[Notebook 90](../examples/notebooks/90_dynamic_multi_region_bo.ipynb)、
出力別評価は[Temporal multiobjectiveガイド](guide/temporal_multiobjective.md)を参照。

### Explicit builder compatibility

既存の `check_compatibility` と `recommend` には Builder 名も明示できます。
例えば `recommend(spec, model="make_dynamic_gp", acquisition="make_dynamic_acquisition")`
は時系列の単一出力 BO に対する条件付き候補です。
Builder は通常のクラス一覧や自動推薦には混在させず、生成されたモデル・獲得関数の
Posterior、method、クラス数、到着履歴などは実行時に確認します。


## Forecast workflow

BO・AL を使用しない予測は `robotorchan.workflow.forecast` から実行できます。
既に学習済みのモデルと予測入力を渡し、既存の予測関数を選択します。

```python
from robotorchan.workflow import forecast

result = forecast(model, future_X, method="joint", num_samples=128)
```

回帰では joint / direct / recursive / scenario / recursive_scenario、
分類・順序回帰では classification / classification_recursive /
classification_scenario / classification_recursive_scenario /
classification_multitask を指定できます。
引数は各既存予測関数と同じであり、戻り値も既存の ForecastResult または
ClassificationForecastResult のままです。
学習済みモデルの学習時点や未来特徴量の入手時点は呼出側の責任です。
予測経路は自動学習・候補生成・Study の作成を行いません。

### Rolling-origin forecast evaluation

`backtest_forecast` は既存の回帰・分類 Rolling-origin 評価を利用します。
各起点で到着済みの観測だけを predictor に渡し、未到着の観測は NaN にします。
モデル学習・更新・前処理は predictor 内で実施してください。

```python
from robotorchan.workflow import backtest_forecast, forecast


def predictor(past_times, past_values, future_times):
    # fit_at_origin is a user-supplied training function.
    model = fit_at_origin(past_times, past_values)
    return forecast(model, future_times[:, None], num_samples=128)


result = backtest_forecast(
    times,
    values,
    predictor=predictor,
    origins=[10, 20, 30],
    horizons=3,
    available_times=available_times,
)
```

分類の場合は `observation_kind="binary"` / `"multiclass"` / `"ordinal"` を指定します。
多クラス・順序回帰では num_classes を指定し、順序回帰の評価は順位を考慮します。
外部で学習済みのモデルや特徴量に未来情報が含まれるかまでは検査できません。


### 動的GPのBuilderと予測評価の実行例

動的 GP の Builder と既存の fit を利用する場合、各起点で未到着・欠測行を除外します。
使用する Builder が決まっているため、文字列でFactoryに渡さず直接呼び出します。
次の例は時刻と既知の外生特徴量を入力とする回帰です。

```python
import torch

from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.workflow import backtest_forecast, forecast

times = torch.linspace(0, 1, 20, dtype=torch.double)
values = (3 * times).sin()[:, None]
available_times = times.clone()
available_times[4] = times[8]


def predictor(past_times, past_values, future_times):
    valid = torch.isfinite(past_values).all(-1)
    t = past_times[valid]
    X = torch.stack((t, t.square()), dim=-1)
    model = make_dynamic_gp(X, past_values[valid], decision_time=past_times[-1])
    model.fit()
    model.eval()
    query = torch.stack((future_times, future_times.square()), dim=-1)
    with torch.no_grad():
        return forecast(model, query, num_samples=128)


result = backtest_forecast(
    times,
    values,
    predictor=predictor,
    origins=[6, 10, 14],
    horizons=3,
    available_times=available_times,
)
print(result.metrics.rmse)
print(result.metrics.crps)
```

外生特徴量はこの例のように起点で既知の値、または起点で生成した予測シナリオを使います。
到着時刻が起点より後の目的変数は学習に含めません。
分類・順序回帰の場合も既存の分類モデル Factory と fit を利用し、
確率予測には method="classification" を指定します。

### Study trial clocks

既存の scalar Study の外部候補登録では decision_time と evaluation_time を指定できます。
時刻付きの試行は tell / complete_trial で available_time を明示して完了します。
available_trials(decision_time) はその時点で利用可能な完了試行だけを返します。
通常の時刻なし試行の契約は変更しません。時刻付き ask と部分測定の利用方法は以下のとおりです。

Timed scalar ask fixes the evaluation time in a configured context coordinate.
Use `context_names=("t",)` when creating the Study and supply
`study.ask(decision_time=0.0, evaluation_time=1.0, time_name="t")`.
The existing generator uses only arrived scalar outcomes; known running or delayed
trials become pending inputs for acquisitions that expose X_pending.
A default improvement threshold is predicted at the target context, not taken from
historical outcomes. Timed history cannot be used by an untimed ask.

Timed partial measurements record a separate `output_available_times` mapping in
`Study.tell`. Each newly observed output needs its own finite arrival time.
`available_observations(decision_time, output)` returns output-projected snapshots
with only the requested arrived value, its arrival time and its recorded cost.
These are training views, not full trial lifecycle records; use Study.trials
for storage and resume. DataFrame exports include clock columns when timestamped
trials exist. Timed decoupled candidate generation uses the existing proposer with temporal=True.
Timed retries require explicit new decision and evaluation clocks.

The existing create_decoupled_proposer accepts temporal=True with fixed per-output
costs and a total budget. Its model factory receives only arrived training pairs;
pending_fantasies uses the output-specific unresolved mask, including recorded but
not yet available values. The existing ledger accounts for all recorded actual
costs and outstanding running reservations. This is a current ledger, not a
historical cost replay. Discrete fidelity-dependent reservations are supported as described below.

Use `study.retry_failed(number, decision_time=4.0, evaluation_time=5.0, time_name="t")`
to reschedule only missing outputs, preserving other coordinates and the original
partial observations. Existing retry budget checks and candidate constraints apply.

For discrete shared evaluation fidelity, specify `fidelity_name` and
`fidelity_costs={level: {output: cost}}` instead of fixed `output_costs`.
The temporal optimizer enumerates configured levels. Study reconstructs the
ledger using the fidelity stored in each trial's parameters; actual reported
costs override estimates. Retries preserve the original fidelity. This does not
implement continuous fidelity or historical cost replay.

多忠実度の評価では、予算に収まらない忠実度を候補探索から除外します。
未完了の試行を含む履歴から Study を復元した場合も、予約済みコストを再計上します。
観測の到着に伴い予約が実績コストに置き換わります。予算は現在の記録に基づくため、
過去の意思決定を再現する場合はその時点の履歴スナップショットを使用してください。


### 時刻付きStudyによる部分測定の実行手順

[Notebook 91](../examples/notebooks/91_temporal_factory.ipynb) の多忠実度Study例では、既存の `create_study` と `create_decoupled_proposer` を使用します。モデルは独立出力の ModelListGP、獲得関数は `qDecoupledExpectedPredictiveInformationGain`、候補探索は Sobol です。

判断時刻を s、評価時刻を t、出力 j の観測到着時刻を a_j とすると、学習に使用できる観測は a_j <= s を満たすものです。評価時刻は t >= s とし、探索中は固定します。未到着出力は学習値として扱いません。Pending fantasy を使用する場合は出力別マスクで未解決の測定を表現します。

離散忠実度 f と測定マスク m に対する予約費用は、選択された出力の費用 c_j(f) の総和です。残予算は総予算から記録済み実績費用と未完了予約費用を引いた値です。実績費用が報告された場合は推定費用に優先します。情報利得の予測対象は高忠実度に設定できますが、測定候補は予算内の忠実度に限定されます。

1. `context_names=("t",)` と出力名を指定して Study を構築する。
2. `ask(decision_time=..., evaluation_time=..., time_name="t")` で候補と測定マスクを取得する。
3. `tell(..., observations=..., output_available_times=...)` で到着した出力を記録する。
4. 失敗した測定は `retry_failed` に新しい判断・評価時刻を渡して再試行する。
5. 再起動時は同一構成と `initial_trials=previous_study.trials` で履歴を復元する。

Notebook の例では GP のハイパーパラメータ学習を省略しています。実務では初期履歴も含めて判断時点までに到着したデータのみを用い、前処理と学習を各判断時点で実施してください。履歴復元は現在の台帳の再構成であり、過去時点の費用や乱数状態の厳密な再現ではありません。連続忠実度と出力別忠実度はこの Study 統合の対象外です。

## Portable configuration (Stage 0)

通常のPythonでは直接クラス・Factoryを利用できます。外部アプリとの連携や設定の保存には
`robotorchan.configuration` の version 1 descriptor を使用します。

```python
from robotorchan.configuration import build_component, configuration_schema

model = build_component(
    {
        "version": 1,
        "kind": "model",
        "type": "SingleTaskGP",
        "params": {"train_X": [[0.0], [0.5], [1.0]], "train_Y": [[0.0], [1.0], [0.0]]},
    }
)
model.fit()
schema = configuration_schema("model", "SingleTaskGP")
```

数値配列は直接記述できます。学習済みモデル等は `{"$ref": "model"}` と
信頼済みの references mapping で渡します。JSONの文字列をコードとして実行しません。

| API | 役割 |
| --- | --- |
| list_configuration_kinds / list_configurable_components | 設定対応の正本 |
| configuration_schema / validate_config | JSON Schema・構造検証 |
| build_component | 元のモデル・部品・設定済みCallableを生成 |
| check_workflow_config | native compatibility 判定 |
| discovery.list_components / describe_component | Factory一覧・署名・設定対応状況 |
| reproducibility.save_study_history / restore_study | スカラーStudy履歴の保存・復元 |

設定対応と全引数対応、実行検証は別です。多目的qLogNEHVI・qKGの基本構成を追加しましたが、
高度な目的変換、partitioning、出力制約、専用探索、全派生モデルは直接Python APIも使用します。
履歴復元は学習済み状態や乱数状態の完全復元ではありません。FastAPI/MCPの認証・参照管理・
資源制限は別サービスの責務です。

### Configuration coverage and signature audit

`python scripts/audit_configuration.py --output configuration-audit.json`
で登録識別子の対応率と引数差分を出力できます。CIでも同名のartifactを保存します。
`discovery.configuration_parameter_audit(kind, name)` は単一部品の差分を返します。
可変長キーワードで受け取る引数は未検証候補として区別します。
対応率は識別子ベースであり、全引数対応率や数値的な実行成功率ではありません。

`discovery.configuration_coverage(kind)` はFactoryの登録識別子を次の区分で集計します。

| 区分 | 意味 |
| --- | --- |
| direct | その名前で設定記述が可能 |
| alias_only | 正式名（canonical_name）に設定対応済み。別名ではなく正式名を設定で指定 |
| base_class_only | 継承・拡張用の基底クラス。具体的な派生クラスを設定で指定 |
| unverified | 設定対応が未確認 |
| import_unavailable | 依存関係等により解決できない識別子 |

`configuration_only` はFactory側に存在しない設定名を別途報告します。
`SklearnBinaryClassifier` と `SklearnMulticlassClassifier` は基底クラスに分類し、
対応済み件数には含めません。既存のPython APIは引き続き利用できます。


#### Forecast acquisition configuration

Use `ForecastLogEI`, `TemporalLogEHVI`, or `ForecastLogEHVI` as the acquisition
`type` in a version 1 descriptor. Supply an evaluated model reference and
explicit reference designs. Forecast builders also require `context_indices`
and `scenarios`; optional `weights` specify scenario probabilities. The
hypervolume builders additionally require `ref_point`, `target_time` and
`objective_indices`, with optional `constraint_indices`. The reference pool
must be feasible under the native builder's assumptions. Configuration does
not fit the model or certify reference feasibility.

## Study の最適化実行制御

[実行制御・スケジュールの理論と実装](guide/study_optimization_control.md) を参照してください。
