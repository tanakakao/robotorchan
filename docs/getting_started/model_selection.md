# Model selection

robotorchan では、モデルの複雑さではなく **データ生成過程と探索空間の構造** から surrogate を選びます。
まず標準 GP を基準にし、通常 GP のどの仮定が問題と合わないかを確認してください。

## 問題設定から選ぶ

| 問題設定 | 主な候補 | 判断の要点 |
|---|---|---|
| 通常の連続入力回帰 | `SingleTaskGP` | 最初のベースライン |
| 連続 + カテゴリ | `MixedSingleTaskGP` | カテゴリを連続値として扱わない |
| Fidelity がある | `SingleTaskMultiFidelityGP` | fidelity 間の情報共有 |
| 関連タスク | `MultiTaskGP`, `KroneckerMultiTaskGP` | 観測設計とタスク相関を確認 |
| 独立した複数出力 | `ModelListGP` | 出力間共分散が不要 |
| 大規模データ | `SingleTaskVariationalGP` | inducing-point approximation |
| 高次元・少数有効変数 | SAAS / MAP-SAAS | sparsity 仮定を確認 |
| 既知の低次元表現 | PCA / PLS / Random Projection 系 | reducer の意味を確認 |
| 非線形な低次元表現 | AE / VAE / Joint 系 | representation learning が必要 |
| 高次元探索空間 | REMBO / HeSBO / ALEBO / TuRBO / BAxUS | surrogate と search strategy を分けて考える |
| 外れ値・heavy tail | Relevance Pursuit / Student-t / Contaminated | 外れ値生成機構の仮定が異なる |
| 入力依存ノイズ | Heteroskedastic / Joint Heteroskedastic | mean と noise の構造を区別 |
| 反復測定 | Replicate Noise | replicate から noise を推定 |
| 入力値が不確か | Uncertain Input | observation noise とは別問題 |
| カテゴリ入力が不確か | Uncertain Categorical | カテゴリ確率を扱う |
| 非定常な応答 | Nonstationary GP | noise 非定常性との違いに注意 |
| 非線形な階層的確率表現 | DeepGP (SingleTask / Mixed / MultiTask / Mixed MultiTask) | variational trainingとMC posteriorを確認 |
| Tensor / structured output | HigherOrder / LatentKronecker | 出力軸の構造を利用 |
| 条件付き探索空間 | Hierarchical GP | 親変数で有効次元が変化 |
| Context 構造 | SAC / LCEA / LCEM | context の意味と観測形式を確認 |
| Preference data | `PairwiseGP` | 絶対値ではなく比較を学習 |
| 非GP回帰 | Random Forest / Extra Trees / Gradient Boosting / NGBoost | posterior の意味と対応する獲得関数を確認 |
| 時刻に依存する応答・将来予測 | 時間カーネル、状態空間GP、Streaming GP | 学習時刻、評価時刻、観測到着時刻を区別 |
| 既知の物理式・シミュレータ | 物理平均、残差GP、物理カーネル | 物理モデルの誤差・不確かさを区別 |

時系列のモデル・予測部品は `robotorchan.models.temporal` / `robotorchan.temporal`、
物理コンポーネントは `robotorchan.physics` から利用します。
[時系列予測](../guide/temporal_forecasting.md)、[物理知識の学習経路](../guide/README.md)、
[非GPモデル](../models/non_gp.md) を参照してください。

## Classification を選ぶ

分類モデルの公開名前空間は `robotorchan.models.classification` です。
分類ではlabelの生成過程と予測不確実性の意味から選びます。二値・多クラス・順序カテゴリでは観測尤度と予測の意味が異なります。

| 問題設定 | 候補 | 選択上の注意 |
|---|---|---|
| 順序のない3クラス以上 | `MulticlassSingleTaskGPClassifier` | クラス確率を扱う |
| 順序カテゴリ | `OrdinalSingleTaskGPClassifier` | カテゴリ順序と閾値を扱う |
| 通常の二値分類 | `BinarySingleTaskGPClassifier` | Bernoulli variational GPを基準とする |
| 連続・カテゴリ混合 | `MixedBinarySingleTaskGPClassifier` | カテゴリを連続距離として扱わない |
| 高次元 | SAAS / reduced / ALEBO / Joint Encoder classifier | 表現・疎性の仮定を比較する |
| 誤ラベル | label noise / contaminated classifier | 観測ラベルの生成機構を区別する |
| 不確かな入力 | continuous / categorical uncertain-input classifier | 観測ノイズとは別に周辺化する |
| 非GP | Random Forest / Extra Trees / boosting classifier | latent GP posteriorを仮定しない |
| モデル間の不一致 | GP / bootstrap / heterogeneous ensemble | 構成モデルの確率差を利用する |

確率校正、conformal prediction、reliability / OOD診断はモデルに直積的に追加せず、
予測確率を受け取る独立レイヤーで扱います。詳細は
[Classification model guide](../models/classification.md) を参照してください。

## Mixed は独立した問題軸

Mixed は「モデルファミリー」だけではなく入力空間の性質です。Robust、Multi-task、
Multi-Fidelity、Reduced、高次元モデルにも Mixed 版があります。

カテゴリ変数があるという理由だけで `MixedSingleTaskGP` に固定せず、まず
Robust / Multi-task / Reduced などの問題構造を決め、その上で対応する Mixed 実装が
あるかを確認してください。

## Multi-task と Multi-objective を区別する

Multi-task は関連タスク間で統計的に情報共有するモデル化です。Multi-objective は複数目的を
同時に最適化する問題設定です。複数目的だから `MultiTaskGP` が必須というわけではなく、
独立 GP を `ModelListGP` でまとめる構成もあります。

## 高次元では model と search strategy を分ける

高次元問題では、surrogate model の表現能力と acquisition function の探索方法を分離して
判断します。SAAS や Reduced GP は surrogate 側、REMBO / HeSBO / ALEBO / TuRBO /
BAxUS は主に探索側の選択肢です。

詳細は [高次元モデル選択](../models/high_dimensional_model_selection.md) と
[高次元探索戦略](../optimization/high_dimensional_search.md) を参照してください。

## Robust / Noise / Uncertainty は原因から選ぶ

外れ値、heavy-tailed residual、入力依存ノイズ、反復測定、入力不確かさ、非定常性は
似た予測誤差を生むことがありますが、モデルが仮定する生成機構は異なります。

Student-t観測ノイズを扱う場合は [Student-t GP](../models/student_t_gp.md)、
入力依存の潜在関数の滑らかさを扱う場合は
[Nonstationary GP](../models/nonstationary_gp.md) を参照してください。
どちらもSingleTaskだけでなくMixedやMultiTaskの実装があります。

詳細は [Robust / Noise model guide](../models/robust_noise.md) と
[モデルファミリー別ガイド](../models/README.md) を参照してください。

## DeepGPを選ぶ場合

DeepGPは確率的な階層構造を持つvariational surrogateです。
単一タスク、Mixed単一タスク、long-format MultiTask、Mixed MultiTaskの実装があり、
通常のExact GPと同じ学習手順を仮定しないでください。
[DeepGP guide](../models/deep_gp.md) に入力構造と学習契約をまとめています。

## 予測モデルと意思決定の方法を分ける

文脈付き・因果・動的・部分観測BOでは、モデルだけでなく実験可能な変数や観測時刻、
介入・評価マスクを決める必要があります。[Optimization guides](../optimization/README.md) を参照してください。
パラメータ推定・モデル識別・意思決定を目的とする場合は
[ベイズ実験計画](../guide/acquisition/09_active_learning.md)、入力不確かさの伝播と感度を知りたい場合は
[UQ](../guide/34_uncertainty_quantification.md)・[感度分析](../guide/35_sensitivity_analysis.md) を参照してください。

## Capabilityによる構成選択

`ProblemSpec` の `observation_kind` は regression / binary / multiclass / ordinal を区別します。
`evaluate_components` で候補を絞り、`check_compatibility` と `recommend` で獲得関数・Optimizer・Search Strategyを含む構成を確認できます。
静的な適合判定は予測精度や最適化性能の順位ではありません。
利用方法は [Capability-aware workflow](../capability_workflow.md) と
[Notebook 63](../../examples/notebooks/63_capability_recommendation.ipynb) を参照してください。

## 詳細へ進む

このページはモデル選択の入口であり、個別モデルの説明を置き換えるものではありません。
各モデルファミリーの用途、API、制約、Mixed 対応、Notebook は
[Model guides](../models/README.md)、全体索引は [モデル概要・使い所](../models.md)、
理論的背景は [Theory](../theory/README.md)、実行例は
[Examples](../../examples/README.md) を参照してください。
