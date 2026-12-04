# API・運用・拡張性の比較

同じ初期データから候補を出し、評価値を戻せるところまで、公開APIを使って比較した。
単目的の直接比較では (x in [0,1])、目的 (1-(x-0.7)^2) の最大化、
共通の既観測4点を使う。候補は1点で、候補の座標と実測した目的値を保存する。
他の問題では既存の比較Adapterと、Phase 6・7で実行済みの手法を再利用した。
このPhaseの実測対象はAPIの契約と一連の操作であり、最適化性能の比較は
[Optimization](../optimization/README.md)、[Advanced BO](../advanced_bo/README.md)、
[Active Learning](../active_learning/README.md)を参照する。

## 共通シナリオと実行証拠

57件中56件で候補提案、評価登録、復元、または想定した入力検証の契約を確認した。
1件はBayBEの観測制約用Adapterが未対応。Mixed、多目的、q=2はそれぞれ6経路、
観測制約は5経路で実行できた。各シナリオ内で初期観測のハッシュが一致し、
返った候補数と評価・登録件数も一致した。意図的に発生させた警告や例外は
[実行ログ](api-results.json)に残した。

| シナリオ | 実行した操作 | 対応するコード |
| --- | --- | --- |
| 単目的BO | robotorchanの低層・Factory・Study、BoTorch、Ax、Optuna、BayBE、BoFireで共通観測を利用して1点提案 | [直接API例](../../workflows/api_workflow_examples.py) |
| DataFrame | 同じ `x`・`score` 列をStudy、Optuna、BayBE、BoFireに入力し、結果を登録 | [直接API例](../../workflows/api_workflow_examples.py) |
| Mixed BO | Mixed Quadraticの連続・整数・カテゴリを各ライブラリの表現で指定し、候補を検証して評価 | [比較Adapter](../../optimization/adapters.py) |
| 多目的BO | Branin–Currinの2目的の値を登録。直接GPでは目的の向きと参照点を指定 | [比較Adapter](../../optimization/adapters.py) |
| 制約付きBO | Constrained Annulusの観測制約付き。実行可能性は評価後に判定 | [比較Adapter](../../optimization/adapters.py) |
| バッチ候補 | 同じBraninの観測から2点を取得し、2点分の結果を登録 | [比較Adapter](../../optimization/adapters.py) |
| Multi-Fidelity BO | BoTorch・robotorchanのGPから、既知コスト付きMFKGで設計と忠実度を選び、評価とコストを記録 | [Phase 6実装](../../advanced_bo/multifidelity_comparison.py) |
| 分類能動学習 | robotorchan、scikit-learn、scikit-activemlで二値分類の予測を使って1点選び、ラベルを取得して再学習 | [Phase 7実装](../../active_learning/active_learning_comparison.py) |
| カスタムモデル | 共通のMatérn 5/2共分散を設定し、BoTorch直接とrobotorchan Callable Factoryで学習 | [直接API例](../../workflows/api_workflow_examples.py) |
| カスタム獲得関数 | 公開 `AcquisitionFunction` を継承した事後分散の獲得関数を、両経路で評価して候補を生成 | [直接API例](../../workflows/api_workflow_examples.py) |
| 保存・再開 | Studyの履歴、OptunaのSQLite、AxのJSON、BayBEのCampaign JSONを新規オブジェクトに読み込む | [直接API例](../../workflows/api_workflow_examples.py) |
| 外部評価連携 | Study、Optuna、Axで試行IDを含むJSON依頼を生成し、戻った同一IDに評価値を登録して次の試行を開始 | [直接API例](../../workflows/api_workflow_examples.py) |

Mixed、多目的、観測制約、バッチの各ケースでは評価前に8点を共通観測として渡す。
各候補には元の目的関数と制約関数を適用し、各ライブラリに結果を登録する。
カテゴリは適応先の表現に変換し、評価時は共通の数値コードに戻す。
観測制約を使う候補が実行時に違反することはありうる。
既知の入力制約は候補の探索領域を制限する別の機構である。
ローカルなAdapterで未対応の経路は、その境界を記録し、ライブラリ全体の対応状況は
上流資料で確認できる範囲で扱う。BayBEの探索空間に与える入力制約は
[上流の制約ガイド](https://emdgroup.github.io/baybe/latest/components/constraints.html)を参照。

### 単目的のコード量

補助関数を含む直接実行例のPython構文木から、文、利用したimport名、
明示したキーワード引数の数を数えた。空行・コメント・docstring、共通の目的関数・
初期データ・検証ランナー・共有の最適化設定は集計外。ファイル分割や書き方で
変わる値なので、何を明示できるか、何をライブラリが管理するかと併せて読む。

| 経路 | 文 | 利用したimport名 | 明示キーワード引数 | 設定・管理の中心 |
| --- | ---: | ---: | ---: | --- |
| robotorchan Low-level | 7 | 3 | 1 | モデル、最大化の基準値、候補探索 |
| BoTorch Low-level | 7 | 5 | 1 | モデル、周辺尤度と学習、獲得関数、候補探索 |
| robotorchan Factory | 8 | 3 | 2 | コンポーネント名、Optimizerの既定値 |
| robotorchan Study | 11 | 1 | 5 | 探索空間、既存試行、候補数、評価結果 |
| Ax | 12 | 2 | 9 | パラメータ型、目的メトリクス、実験と試行ID |
| Optuna | 11 | 4 | 9 | Distribution、Sampler、試行と値 |
| BayBE | 10 | 6 | 4 | SearchSpace、Target、観測表 |
| BoFire | 10 | 7 | 13 | Domain、Strategy、観測表と有効フラグ |

低層2経路はモデルの学習と事後分布の取得を明示する。StudyとClientの経路には
既観測の登録、評価のIDへの紐付けまで含まれる。Axの既定生成戦略はこの
小さい初期予算ではSobolから提案したため、候補座標をGP同士の性能差には使わない。

## robotorchanの入口を使い分ける

| レイヤー | 実行した入口 | 利用時に明示すること |
| --- | --- | --- |
| Low-level | `SingleTaskGP` → `fit()` → `posterior()` → BoTorchの獲得関数 → `optimize_acqf` | Tensorの形状とdtype、最大化の向き、学習条件、獲得関数の設定、評価後のデータ更新 |
| Factory | `create_model`、`create_acquisition`、`create_optimizer` | モデルや獲得関数は既存コンストラクタの引数を使う。Optimizerの既定値を束縛した後に候補生成を呼ぶ |
| Workflow | `ProblemSpec`、`list_*`、`check_compatibility`、`recommend`、`create_search_strategy` | 入力・目的・バッチ条件を宣言し、推薦候補と条件を読んで選択する。推薦は候補構成の列挙 |
| Study | `create_study` → `ask`／`ask_batch` → `tell` | 実験IDと観測を管理する。外部評価の戻りは同じIDに登録する。同期評価では `Study.optimize` も利用できる |

公開されているWorkflowの組み立ては `recommend(...)` の結果を
`create_study(recommendation=...)` に渡す経路を測定した。
Factoryの `create_search_strategy` は元の戦略クラスを構築する。
候補が生成できるかは、Compatibilityの判定に加え、
モデルや獲得関数の実際の引数と最適化条件に依存する。
モデル単体の `posterior()` と学習設定にアクセスしながら実験管理も必要なときは、
どのオブジェクトが各責務を持つかを先に決めておくと調査しやすい。
詳しい契約は[Capability Workflow](../../../../docs/capability_workflow.md)と
[モデル・獲得関数の接続ガイド](../../../../docs/optimization/unified-api-workflow.md)を参照。

低層APIの主要部分は次の形になる。`X` は `n×d`、
`Y` は `n×1`、`bounds` は `2×d`。BoTorch版では
`fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))`
で学習する。どちらの経路でも事後平均と分散を取得できるため、
探索の候補点と不確かさを同じ図に載せられる。

```python
from botorch.acquisition.logei import qLogExpectedImprovement
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf

model = SingleTaskGP(X, Y)
model.fit()
posterior = model.posterior(X)
acq = qLogExpectedImprovement(model, best_f=Y.max())
candidate, value = optimize_acqf(acq, bounds, q=1, num_restarts=2, raw_samples=24)
```

Factoryはモデルの登録名、獲得関数の登録名、Optimizer名を設定として保存したい場合に適する。
拡張例では、元のBoTorch契約のままカーネルと独自獲得関数を渡す。
Optunaでモデルやポリシーを替える場合の主な入口はSampler、
AxではGenerationStrategyとその設定、BayBEではRecommender、
BoFireではDomainに対応するStrategyである。
この比較で独自クラスを実行したのはrobotorchanとBoTorch。各上流の拡張契約と、
ここで直接実行した経路を区別して判断する。

## 表データ・バッチ・外部実験

| 入口 | 観測の入力と出力 | 実験を運用する際の違い |
| --- | --- | --- |
| robotorchan Study | 表の列を数値化して既観測を登録。履歴は `trials_dataframe()` で取得 | 整数ID、状態、目的値を扱う。DataFrame入力の列選択と型変換は呼び出し側 |
| BoTorch | Tensorで学習し、事後分布と候補Tensorを受け取る | 評価、永続化、試行状態を呼び出し側で実装。既存PyTorchパイプラインには直接接続できる |
| Ax Client | パラメータ辞書を返し、試行indexとメトリクス辞書を受け取る | 複数試行の上限や生成戦略の状態に依存。外部評価はindexで照合 |
| Optuna | Distributionを宣言し、`ask` でTrial、`tell` で値を渡す | 複数回の `ask` と、共同獲得関数での候補同時選択は別の操作 |
| BayBE | `recommend` と `add_measurements` がDataFrame | 既存の実験表に合わせやすい。未測定候補も必要に応じて表として渡す |
| BoFire | `ask` と `tell` がDataFrame。結果列のほか `valid_score` を記録 | Domainで特徴量、目的、制約を宣言。戦略ごとのバッチ・保留契約を確認して使う |

robotorchan Studyの `ask_batch(q)`、BoTorchのq獲得関数、
Axの `get_next_trials(max_trials=q)`、Optunaの `ask` の反復は、
いずれも複数候補の運用に用いられるが、候補の共同最適化と保留点の扱いは別々に確認する。
実行ログには各経路の `batch_method`、返った候補点数、観測値を残している。

保存・外部評価の比較では、ファイルを読み込んで別インスタンスを構築した後に
結果を登録した。評価プロセス相当の関数には依頼ファイルのパスだけを渡す。
評価機器への配信、重複通知の排除、ユーザー間の同時書き込み、クラッシュ回復は
各運用システムの契約に依存する。

| 再開経路 | 実行内容 | 保存範囲の意味 |
| --- | --- | --- |
| robotorchan | スカラTrial履歴をアプリ側のJSONに保存し、`initial_trials` で復元。発行済みIDに `tell` | Studyはメモリ内。試行履歴と構成はアプリ側で保持。GPや乱数・戦略の厳密な状態復元はこの経路に含まれない |
| Optuna | SQLiteにTrialを保存し、`load_study` 後に元のIDへ `tell` | RDBに観測と状態を保存。例ではSamplerを新規作成。乱数軌道の一致は検証範囲外 |
| Ax | ClientをJSONへ保存し、読み込み後に元のindexへ `complete_trial` | Clientの設定・実験履歴の往復を検証。次候補の完全一致やSQL運用は検証範囲外 |
| BayBE | Campaign JSONを復元し、観測数を確認して推薦と観測登録を継続 | 測定済みCampaignの継続を検証。試行IDを使った結果照合はこの例の対象外 |

### 入力エラーと警告

| 経路と入力 | 観測した反応 |
| --- | --- |
| robotorchan Factoryで未知のOptimizer名 | `ValueError` に未知の名前が含まれ、`list_optimizers()` を案内 |
| BoTorchで1次元の `train_Y` | `BotorchTensorDimensionError` が期待する出力次元を示す |
| Ax Clientで実験設定前に候補要求 | `AssertionError` が実験設定または読み込みを案内 |
| Axで `x∈[0,1]` の実験に `x=1.5` を手動登録 | `RuntimeWarning` を出し、試行を登録 |
| Optunaで下限1・上限0の分布を作成 | `ValueError` が上下限の順序と指定値を示す |
| BayBE・BoFireで観測表の `score` を省略 | `ValueError` が不足する列を示す |

既知の入力制約 `x≥0.55` では、robotorchanの `CandidateConstraints` と
BoTorchの `inequality_constraints` を通して候補を生成し、実行可能性を検証した。
外部入力の形状・列名・境界は、利用するライブラリの最適化APIと
手動登録APIそれぞれの契約を確認する。分類の更新後に1点だけを予測した場合、
robotorchan標準二値GPは `(2,)`、外部2経路は `(1,2)` を返した。
共通形式の表に格納する際は、クラス軸と候補軸を明示的に揃える。

数値のカーネル・獲得関数・候補制約を一つずつ検証する研究では
低層APIが観察しやすい。登録名で再現できる構成を配布する場合はFactoryが適する。
手計測や別装置の結果を戻す運用では、試行ID付きのStudy、Ax、Optunaの管理契約が重要になる。
測定済みの工程条件と結果をDataFrameで管理している運用では、BayBEとBoFireは
候補と観測の表をその場で受け渡せるため、変換箇所を少なくできる。

## ソフトウェア品質・採用時の条件

実行環境はLinux x86_64・CPython 3.12・CPU・float64。配布物が宣言する
Python範囲、依存ロック、環境の実測結果、上流のリリースおよびCIを確認できるリンクを記録する。
Python下限はREADMEの例や別の版から推測せず、実行したwheelのメタデータを参照する。
OSをまたぐ動作、各上流CIの網羅性、並列DB運用性能、普及度はこの実行で測定していない。
ライセンスは上流の配布情報・LICENSEを参照し、利用時は依存ライブラリの条件も確認する。

| ライブラリ | 導入と運用の確認先 | 品質・拡張性を確認する箇所 |
| --- | --- | --- |
| robotorchan | [Installation](../../../../README.md)、[PyPI](https://pypi.org/project/robotorchan/) | [CI定義](../../../../.github/workflows/ci.yml)、[変更履歴](../../../../CHANGELOG.md)、[LICENSE](../../../../LICENSE) |
| BoTorch | [上流リポジトリ](https://github.com/pytorch/botorch)、[Multi-Fidelityチュートリアル](https://botorch.org/docs/next/tutorials/discrete_multi_fidelity_bo) | [リリース](https://github.com/pytorch/botorch/releases)、[Actions](https://github.com/pytorch/botorch/actions)、[モデルと獲得関数のAPI](https://botorch.readthedocs.io/en/stable/) |
| Ax | [Clientチュートリアル](https://ax.dev/docs/1.2.4/tutorials/getting_started/)、[JSON保存手順](https://ax.dev/docs/1.2.4/recipes/experiment-to-json/) | [上流のコード・LICENSE](https://github.com/facebook/Ax)、[リリース](https://github.com/facebook/Ax/releases)、[Actions](https://github.com/facebook/Ax/actions) |
| Optuna | [RDB再開手順](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/001_rdb.html)、[Storage](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.storages.RDBStorage.html) | [上流のコード・LICENSE](https://github.com/optuna/optuna)、[リリース](https://github.com/optuna/optuna/releases)、[Actions](https://github.com/optuna/optuna/actions) |
| BayBE | [Campaignガイド](https://emdgroup.github.io/baybe/0.14.3/userguide/campaigns.html) | [上流のコード・LICENSE](https://github.com/emdgroup/baybe)、[リリース](https://github.com/emdgroup/baybe/releases)、[Actions](https://github.com/emdgroup/baybe/actions) |
| BoFire | [Domain・Strategyの基本](https://experimental-design.github.io/bofire/docs/tutorials/basic_examples/basic_terminology.html) | [上流のコード・LICENSE](https://github.com/experimental-design/bofire)、[リリース](https://github.com/experimental-design/bofire/releases)、[Actions](https://github.com/experimental-design/bofire/actions) |
| scikit-learn・scikit-activeml | [確率予測GP](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessClassifier)、[能動学習の例](https://scikit-activeml.github.io/development/generated/sphinx_gallery_examples/1-pool-classification/plot-UncertaintySampling-Uncertainty_Sampling_%28US%29_with_Entropy.html) | [scikit-learnのコード・リリース](https://github.com/scikit-learn/scikit-learn)、[scikit-activemlのコード・リリース](https://github.com/scikit-activeml/scikit-activeml) |

| 実行対象 | 固定した版 | 宣言されているPython範囲 |
| --- | --- | --- |
| robotorchan | リポジトリの実行コミット、プロジェクト版 0.1.0 | ≥3.11 |
| BoTorch | 0.18.1 | ≥3.11 |
| Ax | 1.3.1 | ≥3.11 |
| Optuna | 5.1.0 | ≥3.10 |
| BayBE | 0.15.2 | ≥3.10、<3.16 |
| BoFire | 0.5.0 | ≥3.11.0、<3.15 |
| scikit-learn | 1.9.1 | ≥3.11 |
| scikit-activeml | 1.0.1 | ≥3.10 |

上流のガイドにバージョン表記がある場合、実行した版はログの固定バージョンを優先する。
このPhaseの比較対象は既存Adapterの6ライブラリと、分類の2ライブラリ。
Atlas、Google Vizier、Trieste、SMAC3、OpenBoxなどはこのAPI実行表の外にあり、
先行Phaseの機能・実測記録の範囲が適用される。

## 再現

[比較用CPU環境](../../README.md#reproduce-the-smoke-run)を作成してから次を実行する。

```sh
python -m pip install --no-deps --require-hashes \
  -r benchmarks/cross_library/requirements-active-learning-specialist.lock
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cross_library.workflows.api_workflow_comparison --output results/api-workflows.json
```

固定した依存環境で各経路を1回実行する。[実行ログ（JSON）](api-results.json)を参照。結果には例外の種類とメッセージ、
観測された警告の種類、候補と評価結果、実行コミット、依存ロックのハッシュを記録する。
