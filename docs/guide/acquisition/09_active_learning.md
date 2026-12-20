# Active Learning：数式とローカル実装の接続

## 何を最大化するか

Active Learning (AL) は目的関数の最大値を探すBOとは区別し、未観測の応答・分類境界について情報を得るために候補を選ぶ。
[理論9章](../../theory/acquisition/09_active_learning.md)を数理的正本とする。

回帰ではposteriorの平均 `mu(x)` と分散 `v(x)` を取り、`qPosteriorVariance(x)=v(x)`、
`qPosteriorStd(x)=sqrt(max(v(x),0))` を評価する。この二つは非負分散上で順位は単調に対応するが、utilityの**尺度**は異なる。
q>1では各候補の周辺分散を平均して単一のbatch scoreを返す。候補間の相関や重複は考慮しない。

分類では観測ラベル確率 `p(y|x,D)` と潜在GPの確率変数を区別する。ラベルのpredictive entropy `H(Y|x,D)=-sum_c p_c log p_c` と、
モデルの`mutual_information`で評価するBALDは同じ計算ではない。

## 実装への対応

- **`qPosteriorVariance`**
  数学的score / 参照：`v(x)`
  実装所有権と使用するモデルAPI：`active_learning/variance.py::qPosteriorVariance.forward`でImplemented。
  momentsは`model.posterior(X)`へDelegated

- **`qPosteriorStd`**
  数学的score / 参照：`sqrt(max(v(x),0))`
  実装所有権と使用するモデルAPI：`variance.py::qPosteriorStd.forward`がvarianceの返値にclampとsqrtを適用（Extended）

- **`PredictiveEntropy`**
  数学的score / 参照：`-sum p_c log p_c`
  実装所有権と使用するモデルAPI：`classification.py::PredictiveEntropy.forward`が`predict_proba`を呼びentropyを計算

- **`MarginUncertainty`**
  数学的score / 参照：`1-(p_(1)-p_(2))`
  実装所有権と使用するモデルAPI：`classification.py::MarginUncertainty.forward`が上位2クラスの確率差を使用

- **`ProbabilityVariance`**
  数学的score / 参照：class-probability varianceのclass平均
  実装所有権と使用するモデルAPI：`classification.py`からモデルの`probability_variance(X,num_samples)`へDelegated

- **`BALD`**
  数学的score / 参照：predictive entropyと期待conditional entropyの差に対応するmutual information
  実装所有権と使用するモデルAPI：`classification.py`から`mutual_information(X,num_samples)`へDelegated。
  posterior latent varianceではない

- **`LatentStraddle`**
  数学的score / 参照：`beta * sigma_latent - abs(mu_latent)`
  実装所有権と使用するモデルAPI：`classification.py`で`latent_posterior(X)`に基づき境界を評価

`qStraddle`、`qRandomizedStraddle`、`qBoundaryVariance`は[Level Set章](10_level_set.md)へ、
`ExpectedPredictiveInformationGain`は[情報理論章](05_information_theoretic.md)へ分ける。
上表のALクラスはBoTorch-native EI等とは異なるローカル実装である。

## 入出力shapeと拒否条件

`X`の形は通常`batch_shape × 1 × d`であり、acquisitionの返値はcandidate batchに対するscalar scoreとなる。
`qPosteriorVariance`と`qPosteriorStd`はq>1に対応し、q軸の平均分散を使う。分類ALの単一点クラスは`max_q=1`であり、q接頭辞付きのクラスは後述のq-batch契約を持つ。

`qPosteriorVariance`はmulti-output posteriorで`output_index`が無ければ明示的に拒否する。指定時はその出力次元だけを抽出する。
またstructured-output posteriorやensemble posteriorも明示的に拒否する（decoratorがあってもguardは優先される）。

分類の`PredictiveEntropy`は`predict_proba`を要求する。確率varianceとBALDは`num_samples>=2`を要求し、
対応するモデルAPIが無ければconstruct時にTypeErrorとなる。単にGPのlatent `posterior`があれば分類ALを計算できる、という契約ではない。

## 具体的な使い分け

回帰の関数値をできるだけ広く学習する単一点候補には`qPosteriorVariance(model)`が基準となる。未知境界`f(x)=t`の周辺へ集中したい場合は
[Level Set章](10_level_set.md)のqStraddle系を選ぶ。分類ラベルの不確実性を狙う場合は`PredictiveEntropy(classifier)`、モデルパラメータ不
確実性によるラベル情報を狙う場合は`BALD(classifier)`とし、予測確率の意味論を確認する。

この使い分けは推薦基準であり、特定のモデル・optimizer組合せの実行可能性を保証しない。AL optimizerはcandidate constraints、
continuous/discrete、batch shapeに別途対応している必要がある。

### BoTorch / robotorchanとの対応

BoTorch は qNegIntegratedPosteriorVariance など experimental-design 向け acquisition を提供しています。

robotorchan は regression AL 向けに qPosteriorVariance、qPosteriorStd、
ExpectedPredictiveInformationGainを提供し、BoTorch native で十分な手法は再実装しません。

現在の robotorchan-specific acquisition には q、structured output、ensemble posteriorなどに明示的な適用範囲があります。
Theory 上の一般形と現在の実装範囲を混同せず、詳細は次を参照してください。

- [Regression Active Learning guide](../../optimization/regression_active_learning.md)
- [EPIG guide](../../optimization/epig.md)
- [統合契約](../../../docs-internal/contracts/optimization/acquisition-integration.md)

## 補足となる実装上の設計

#### Posterior Variance Sampling：実装上の補足

posterior variance が大きい点は、現在の surrogate がその latent function value を十分に知らない領域です。

#### Negative Integrated Posterior Variance：実装上の補足

BoTorch の qNegIntegratedPosteriorVariance（qNIPV）は、
candidate batch を観測した後の integrated posterior variance を基準に candidate set を評価する考え方です。

#### RegressionとClassification：実装上の補足

本章は robotorchan の現在の regression acquisition theory を中心に扱い、
classification-specific acquisitionを同じ数式へ無理に統合しません。

## 数理モデルとクラス構造

以下は理論で一般的な概念名に分けた箇所の、具体的なモデル・変数・処理の対応です。数学的な導出は対応する Theory 章を参照してください。

qPosteriorVariance はその候補自身の uncertainty を評価します。

- BOとALはposteriorを共有できてもdecision purposeが違う
- qPosteriorVariance / Stdはq>1でもcandidate自身のmarginal uncertaintyを平均する
- candidate setとtarget / integration setを分ける
- qNIPVはpointwise variance上位q点ではなくtarget-region uncertainty reductionを評価する
- predictive varianceが高いこととreducible epistemic uncertaintyが大きいことは同義ではない
- EPIGはcandidate自身のentropyではなくtarget predictionsとのinformation gainを見る
- MESとEPIGはmutual informationを使ってもinformation targetが違う
- current EPIGはq=1 single-output joint-Gaussian finite-target-set contract
- current qPosteriorVariance / Std runtimeはensemble posteriorをrejectする
- classification-specific ALはregression uncertainty acquisitionへ無理に統合しない

```text
qPosteriorVariance / qPosteriorStd
    candidate 自身の uncertainty

Integrated variance / qNIPV
    target region 全体の uncertainty reduction

EPIG
    target prediction についての information gain
```

## marginal uncertaintyを抽出するローカル実装

[variance.py](../../../src/robotorchan/acquisition/active_learning/variance.py)の
`qPosteriorVariance`はBoTorchの`AcquisitionFunction`を継承します。`forward()`はposteriorの分散を取得し、
出力軸を選択し、q軸の平均を返します。`qPosteriorStd`はそれを継承し、非負へclampしてから平方根を取ります。posteriorの構成はモデルへ委譲しますが、
uncertaintyをscoreへ変換する処理は独自実装です。

structured outputやensembleには一意なreductionを定義していないため、型・shapeの条件で拒否します。
これは将来の応答をfantasizeしてtarget全体を評価するBoTorchのqNIPVとも、候補とtargetの情報量を計算するEPIGとも異なる計算です。
EPIGの内部は[情報理論章](05_information_theoretic.md)へ分けています。

使用手順と結果の可視化は[対応するNotebook](../../../examples/notebooks/35_regression_active_learning.ipynb)を参照してください
。


## q-batchの評価方式

`qPosteriorVariance`は候補集合の周辺分散の平均を最大化する。
`qPosteriorStd`はその平均分散の平方根を返す。両者ともq=1で従来の値と一致する。
候補間の相関を直接評価しないため、候補の重複を避ける保証はない。

`qJointPosteriorEntropy`は単一出力のGaussian posteriorに対し、
候補集合の共分散行列を用いてjoint differential entropyを評価する。
これは候補自身の不確実性に基づく基準であり、外部のtarget分布に対するEPIGとは異なる。

## 分類モデルのq-batch周辺不確実性

`qPredictiveEntropy`、`qMarginUncertainty`、`qProbabilityVariance`はq>=1に対応し、各候補の分類不確実性スコアを平均する。`qProbabilityVariance`はクラス方向の平均も取る。
これらは**周辺スコアの集約**であり、ラベルのjoint entropyや候補間の多様性を評価する獲得関数ではない。
従来の`PredictiveEntropy`、`MarginUncertainty`、`ProbabilityVariance`はq=1のまま維持する。

q接頭辞付きの分類獲得関数はBoTorchの`set_X_pending()`と`concatenate_pending_points`を使用し、Mixedの逐次greedy最適化で既選択点を含む集合を評価する。周辺平均型は重複を抑制せず、qBALDの列挙上限はpendingを含む合計点数に適用される。単一点クラスはpendingによる条件付き情報量を評価しない。

## 二値分類のJoint qBALD

`qBALD`は二値分類に限定して、q個のラベルベクトルの同時分布から
`I(Y_X; θ | D) = H(Y_X | D) - E_θ[H(Y_X | θ)]`を推定する。
同一の事後サンプルに対してq点のクラス確率を条件付き独立に結合し、
全`2**q`通りのラベルを列挙する。候補ごとのBALD平均とは異なり、
予測ラベル間の情報重複を考慮する。

計算量がqに対して指数的に増えるため、現在は`1 <= q <= 8`とする。
モデルの`sample_class_probabilities(X)`がq点間で整合する同時事後サンプルを
返すことが前提であり、独立サンプリングするモデルには適用できない。
多クラスおよび大規模バッチへの拡張は対象外とする。

## 潜在決定境界の複数候補評価

`qLatentStraddle`は二値分類の潜在決定境界（潜在値0）を対象とし、
各候補の`beta * sqrt(variance) - abs(mean)`をq方向に平均する。
q=1では既存の`LatentStraddle`と同じ定義になる。
q>1は周辺スコアの平均であり、候補間の相関や多様性は直接評価しない。
既存の`LatentStraddle`はq=1専用のまま維持する。

## 回帰EPIGの複数候補評価

`qExpectedPredictiveInformationGain`は、既存のガウス回帰EPIGを各候補で
評価してq方向に平均する。q=1では既存の
`ExpectedPredictiveInformationGain`と同じ値になる。
これは周辺EPIGの平均であり、複数候補の同時観測による情報利得や
候補間の冗長性を評価するJoint EPIGではない。
単一出力のガウス事後分布を必要とし、EnsemblePosteriorには対応しない。

## Joint EPIG（ガウス回帰）

`qJointExpectedPredictiveInformationGain`は候補集合の同時観測と各ターゲット点の
相互情報量を計算し、ターゲット点について重み付き平均する。
候補間の共分散を含む条件付き分散を使うため、周辺EPIGを平均する
`qExpectedPredictiveInformationGain`とは異なり、重複した候補の情報を区別できる。
単一出力のガウス事後分布と有限のターゲット集合を対象とし、
EnsemblePosteriorには対応しない。

## Pending候補を考慮したJoint EPIG

`qConditionalExpectedPredictiveInformationGain`は、既に評価待ちの候補
`X_pending`があるとき、新規候補`X`の追加情報量
`I(Y_t;Y_X | Y_pending)`を評価する。
実装はJoint EPIGの差分`I(Y_t;Y_pending,X)-I(Y_t;Y_pending)`を使用する。
候補位置を条件にしたガウス情報量であり、未観測の結果をサンプリングする
fantasizationとは異なる。単一出力ガウス回帰のみ対応する。


## 物理パラメータを対象とする実験計画

qGaussianParameterInformationGain は応答の予測分散ではなく、
外部のパラメータ事後共分散に対する共同情報量を最大化します。
感度関数は (..., q, p)、条件付き観測共分散関数は (..., q, q) を返します。
観測共分散には新規観測ノイズと必要に応じて構造誤差を含めます。
線形ガウスモデルでは厳密な情報量、非線形モデルでは局所線形近似です。
両共分散は正定値でなければなりません。
Pending 点は追加観測として共同情報量に含めます。

make_calibration_information_gain は GaussianCalibration の条件付き予測平均の
Jacobian と事後平均に固定した条件付き共分散から上記の獲得関数を構築します。
パラメータ事後分布は校正と同じ推論座標で与え、新規観測分散と数値 jitter を区別します。
パラメータ依存共分散からの情報はこの近似には含みません。
観測追加後は校正と獲得関数を更新します。

手法が決まっている場合はクラスや Builder を直接呼び出します。
設定ファイルなどで名前から動的に選ぶ場合は create_acquisition も利用できます。
外部パラメータ事後分布と明示的な設計コールバックが必要なため、
通常の予測 GP だけを指定する自動モデル推薦の対象ではありません。
既存の optimize_acqf に直接渡します。
詳細は[校正ガイド](../physics_calibration.md)を参照してください。


## 粒子・モデル仮説の情報獲得

qParticleInformationGain は有限の仮説ごとの共同ガウス観測分布から
仮説と新規観測の相互情報量を Monte Carlo で推定します。
仮説の重みは事後確率、base samples は固定した標準正規乱数です。
共同候補数は pending を含めて base samples の列数以下とします。
有限標本推定量は非負や厳密な下界を保証しません。
make_particle_calibration_information_gain は校正の同時パラメータ標本と
条件付き予測分布をこの獲得関数に接続します。
update_gaussian_hypothesis_log_weights は共同観測尤度で仮説の対数重みを更新します。
既観測で条件付けた尤度を使い、相関観測を独立尤度として重複計上しないでください。
通常の予測 GP のみから自動構築する獲得関数ではありません。


### 方程式構造の識別

make_model_discrimination_information_gain は複数の校正問題と事後標本を
Grouped Particle EIG に接続します。モデルごとの事後確率を粒子数で均等に分配し、
係数次元や粒子数が異なる方程式を比較できます。
モデルの周辺尤度は自動推定しません。
同じ観測履歴を条件とするモデル確率を外部から与えてください。


## 物理パラメータ実験計画の最小実行例

次の例は切片と傾きの事後共分散を与え、2点の共同実験を選択します。
観測ノイズ分散は0.1とし、入力範囲は0から1です。

```python
import torch
from robotorchan.acquisition import qGaussianParameterInformationGain
from robotorchan.optim.dispatch import optimize_acqf

P = torch.eye(2, dtype=torch.double)


def sensitivity(x):
    return torch.cat((torch.ones_like(x), x), dim=-1)


def covariance(x):
    return 0.1 * torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)


acq = qGaussianParameterInformationGain(P, sensitivity, covariance)
candidate, score = optimize_acqf(
    acq,
    P.new_tensor([[0.0], [1.0]]),
    q=2,
    num_restarts=2,
    raw_samples=16,
)
```

実験結果を取得した後はパラメータ事後分布を更新し、次の獲得関数を構築します。
この例では物理パラメータの情報量を最大化しており、予測値の最大化ではありません。

## 定量評価と再現手順

固定された候補集合で Random、Variance、目的別の情報獲得基準を比較します。
物理場・境界の評価では固定ハイパーパラメータの残差GPを使用します。
部分観測では測定回数ではなく実際の総費用を一致させます。

```bash
python -m robotorchan.benchmarks.physics.al_report --seeds 0 1 2 3 4 --rounds 6 --num-candidates 21 --decoupled-budget 12 --output physics-al-output
```

基本4シナリオの60試行と部分観測の10試行について、個別記録と集計を保存します。
保存済みの集計は [基本AL](../../../benchmarks/active_learning/results/physics_al/summary.json) と
[部分観測AL](../../../benchmarks/active_learning/results/physics_al/decoupled_summary.json) を参照してください。
線形・等分散・単一点条件ではパラメータEIGとVarianceの順位は一致します。
境界学習と部分観測では専用基準が比較対象を上回らない場合もあります。
5 seedの合成問題は動作と比較手順の予備検証であり、一般的な優位性の証明ではありません。


## ガウス型ベイズ最適実験計画（A・D・E・c・G・I）

既存の qGaussianParameterInformationGain は固定のガウス事前共分散に対する
D 最適性と同じ順序で候補を評価するため、D 専用クラスは追加しません。
qGaussianOptimalDesign は残りの基準を一つのクラスで選択します。

```python
import torch
from robotorchan.acquisition import qGaussianOptimalDesign
from robotorchan.optim.dispatch import optimize_acqf

prior = torch.eye(2, dtype=torch.double)


def sensitivity(x):
    return torch.cat((torch.ones_like(x), x), dim=-1)


def noise(x):
    return 0.1 * torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)


target = sensitivity(torch.linspace(0, 1, 21, dtype=prior.dtype).unsqueeze(-1))
acq = qGaussianOptimalDesign(prior, sensitivity, noise, criterion="i", target_sensitivities=target)
candidate, score = optimize_acqf(
    acq, prior.new_tensor([[0.0], [1.0]]), q=2, num_restarts=2, raw_samples=16
)
```

- criterion="a" は事後共分散のトレース、"e" は最大固有値を減らします。
- "c" は target_sensitivities=(1, p) の一行が表す線形汎関数の分散を減らします。
- "g" / "i" は有限参照集合 (n_targets, p) の最大 / 平均予測分散を減らします。
  I のみ非負 target_weights を指定できます（正規化されます）。
- 返り値は事前損失と事後損失の差で、基準によって単位が異なります。
- Pending は既存 EIG と同じく共同観測に含めます。追加分だけのスコアではありません。
- E/G は非滑らかな場合があり、有限候補探索なども検討してください。
- 共分散更新は線形ガウスで厳密、固定感度の非線形モデルでは局所近似です。
  一実験につきスカラー観測、正定値共分散、固定の潜在予測対象が前提です。
- GP領域全体の積分分散には引き続き BoTorch native qNegIntegratedPosteriorVariance を使います。

直接クラスを指定するほか create_acquisition("qGaussianOptimalDesign", ...) も使用できます。
通常の予測モデルからの自動構築ではなく外部パラメータ共分散と設計コールバックを渡します。
[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb) で基準の違いを確認できます。

## 一般尤度のベイズ期待情報利得（NMC・PCE）

qBayesianInformationGain は外部のパラメータ事後標本を使い、
共同観測尤度を PyTorch Distribution として指定します。
ガウス型の閉形式が使えるときは既存のガウス専用獲得関数を優先します。

- distribution_function(X, theta): X=(..., q, d)、theta=(n, p) を受け、
  batch_shape=(..., n) の分布を返します。event_shape は共同観測全体を表現します。
  独立な q 個の観測なら Independent で q 軸をイベント化します。
- sample_function(distribution, base_samples): 分布の batch_shape と event_shape を
  連結した形状の観測を返します。固定乱数から観測を生成してください。
- outer_samples と contrast_samples は現在の事後分布からの独立な等重み標本です。
  base_samples の先頭軸は outer_samples の標本数と一致させます。
- estimator="nmc" は独立対照標本、"pce" は生成パラメータも分母に含めます。
  有限標本の推定値は厳密な上下界ではありません。
- Pending は共同観測に追加します。乱数の次元は共同観測に合わせて用意してください。
- 離散観測を固定乱数でサンプリングする場合は勾配不要の optimizer="sobol" などを
  使用します。連続観測でも勾配法には再パラメータ化可能な観測生成が必要です。
- NMCで対照尤度がすべてゼロになる場合はエラーを返します。
  PCEの利用や対照標本数の増加を検討してください。
- 外側・対照標本の全組合せを評価するため大規模標本ではメモリに注意します。

直接クラスを指定するか create_acquisition("qBayesianInformationGain", ...) を利用します。
事後推論そのものは行わないため、観測取得後に外部事後標本を更新して再構築します。
[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb) の
一般尤度の節では二値観測を使った候補選択を示します。

## 変分事後を利用した期待情報利得

qVariationalBayesianInformationGain は一般尤度の観測生成契約を再利用します。
正規化された現在のパラメータ分布 prior（batch_shape=()、event_shape=(p,)）と
proposal_function(X, y) を指定します。提案分布の batch_shape は
(..., n_outer)、event_shape は (p,) です。
prior の分布パラメータは入力 X と同じ dtype/device に配置してください。

- estimator="variational": 生成パラメータにおける近似事後と事前の対数密度差。
- estimator="vnmc": 提案標本による重要度サンプリングで周辺尤度を近似。
- estimator="ace": 生成標本の重要度も分母に追加する対照推定。
- VNMC/ACE では proposal_sample_function、proposal_base_samples、
  paired_log_likelihood を追加します。乱数の先頭軸は (m, n_outer)、
  提案標本は (m, ..., n_outer, p) です。
- paired_log_likelihood(X, theta, y) は対応するパラメータと観測の共同対数尤度を
  (m, ..., n_outer) として返します。観測のイベント軸は縮約します。
  生成側 distribution_function と同一の尤度を用いてください。
- 提案分布は現在のパラメータ事後の支持を覆う正規化密度が必要です。
  学習は外部で行い、獲得関数評価中に提案分布を更新しません。
- 離散観測や非再パラメータ化サンプラーには勾配不要の探索を使用します。
  固定した乱数による有限標本値は厳密な上下界ではありません。

通常の create_acquisition と optimize_acqf を再利用します。
[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb) の
変分 EIG の節では線形ガウスモデルの厳密事後を提案として、3推定量を比較します。

## 一般尤度の目的指向実験計画・モデル識別

qGoalOrientedInformationGain は有限の重み付き事後粒子と固定観測乱数から、
目的に関係しないパラメータを周辺化します。
観測分布とサンプラーは一般尤度 EIG と同じ契約です。

- particles=(h, p)、base_samples=(s, h, ...) とし、
  s 個の観測乱数について積分します。weights=(h,) は省略時に等重みです。
- groups=(h,) は非負整数のモデル番号や離散目的量です。
  返り値は目標と観測の相互情報量（nats）です。
- target_values=(h, k) は粒子ごとに評価した連続・ベクトル目的量です。
  返り値は事後平均による二乗誤差の期待削減量です。
- groups と target_values のどちらか一方を指定します。
  連続目標の区間化は離散目標の情報量に相当します。
- Pending は共同観測に追加し、対応する観測乱数を用意します。
- 離散観測では勾配不要の探索を利用してください。
  各観測に全粒子の尤度を評価するため計算量は粒子数の二乗に依存します。

ガウス尤度のモデル識別には既存の qParticleInformationGain と
校正用 Builder を引き続き利用できます。GPの線形予測汎関数には
既存の UQ 向け分散減少基準も利用できます。
モデル事後確率や粒子の生成・更新そのものは外部推論の責務です。
[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb) で
二値観測と非線形目的量の候補選択を示します。

## ベイズ意思決定型実験計画（EVSI）

qExpectedValueOfSampleInformation は終端行動の期待効用改善、または
最小期待損失の削減を評価します。観測モデル・粒子・観測乱数は
目的指向型実験計画と共通の契約です。

- utilities=(h, a) または losses=(h, a) の一方を指定します。
  h は事後粒子数、a は固定された実行可能な終端行動数です。
  損失表は内部で負の効用に変換します。
- prior_expected_utilities() は現時点の行動別期待効用を返します。
  prior_optimal_action() は最適行動の列番号を返します。
- expected_value_of_perfect_information() は同じ意思決定問題における
  EVPI を計算します。真の EVSI の上限ですが、有限標本の推定誤差は残ります。
- 各仮想観測について事後重みを計算し、その都度最適な行動を選びます。
  連続行動を扱う場合は、あらかじめ行動候補を有限集合に離散化してください。
- Pending は共同観測として追加します。実験費用は自動では差し引きません。
- 離散観測には勾配不要の最適化を利用してください。
  連続観測であっても最適行動の切り替わりで非滑らかになる場合があります。

既存の create_acquisition、optimize_acqf を利用できます。
[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb)
では非対称損失を持つ品質判定問題で情報量と意思決定価値を比較します。

## 実用的な実験計画：費用・予算・測定項目

既存の optimize_acqf は integer_dims、categorical_values と
CandidateConstraints を利用できるため、実験計画専用の探索器は不要です。
測定項目をカテゴリ座標として表現し、感度関数または共同尤度の中で
実際に選んだ測定項目を反映します。一行一観測なら異なる項目の共同計画も可能です。

ExperimentalDesignCost は既存の線形尺度の共同獲得関数を構成し直さずに
費用を考慮します。cost(X) は X.shape[:-2] の正の有限な共同費用を返します。
mode="rate" は費用当たり効用、mode="net" は効用から cost_weight 倍の費用を
差し引いた値です。費用を引く場合は単位を揃えてください。

Pending はラッパーにのみ設定し、基礎獲得関数は可変 q に対応している必要があります。
共同効用から pending の効用を引き、新規候補の費用だけを計上します。
符号付きの Monte Carlo 効用を許容します。対数尺度の獲得関数には使用しません。

固定予算を課すには既存の nonlinear_inequality_constraints に
(wrapped.budget_constraint(B), False) を渡します。False は共同 q 全体の制約です。
カテゴリを含む費用には勾配不要の optimizer="sobol" 等が利用できます。
サンプリング探索は実行可能な候補がサンプルに存在しなければ失敗します。
予算制約だけで効用を最大化する場合は、基礎獲得関数を直接最適化し、
同じ予算制約を渡してください。

[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb)
では連続条件とセンサ番号を同時に選び、共同費用・予算を指定します。
既存のGP出力マスク方式とは異なり、外部パラメータモデルの共同尤度や感度を
利用者が定義する方式です。固定イベント形状を前提とし、可変長の観測マスクを
自動的に周辺化するものではありません。


### 線形制約との併用

連続組成比の和を1とする等式制約、各組成の上限制約、
共同実験全体に対する線形不等式制約も、既存の optimizer に指定できます。
次の例は2変数の組成比を持つ微分可能な実験計画獲得関数 acq を使います。
bounds は shape (2, 2) で各組成比が0から1の範囲にあるとします。

```python
candidate, score = optimize_acqf(
    acq,
    bounds,
    q=2,
    equality_constraints=((torch.tensor([0, 1]), bounds.new_ones(2), 1.0),),
    inequality_constraints=(
        (torch.tensor([0]), bounds.new_tensor([-1.0]), -0.7),
        (torch.tensor([[0, 0], [1, 0]]), bounds.new_tensor([-1.0, -1.0]), -1.0),
    ),
)
```

線形不等式は係数との積の和が右辺以上という規約です。
一次元 indices は各実験に同じ制約を課し、二次元 indices は
(実験番号, 変数番号) によって共同実験全体を制約します。
厳密な等式制約には対応する探索器を選択してください。
連続変数の単純なサンプリングでは等式を満たす確率は一般にゼロです。
混合変数のカテゴリ番号は線形制約に直接使わず、
意味のあるカテゴリ別費用や可否を非線形コールバックで表現します。

## 逐次更新・二段階先読み・ロバスト設計

update_hypothesis_log_weights(log_weights, distribution, observed) は
一般尤度の有限粒子事後を対数空間で更新します。
distribution.batch_shape=(h,) と observed.shape=distribution.event_shape を指定し、
返された対数重みを exp() で通常の粒子重みに変換して次の獲得関数を構築します。
粒子の再生成は行いません。ゼロ確率粒子はゼロのままです。
観測履歴を条件とした尤度を使ってください。

qTwoStageExpectedValueOfSampleInformation は一段階 EVSI と同じ引数に加えて
followup_designs=(k, q2, d)、followup_base_samples=(s2, h, ...) を指定します。
各第一段階仮想観測に対して、第二段階候補を比較します。
followup_costs=(k,) は終端効用と同じ単位の費用です。
allow_stop=True なら追加測定の価値が低い場合は停止も選べます。
第一段階費用は外部で扱います。
粒子条件付きの段階間独立性を仮定し、Pending は未対応です。
固定の第二段階候補と終端行動に対する二段階問題であり、
任意長の方策学習や連続的な第二段階最適化は行いません。
粒子数・観測標本数・第二段階候補数を増やすとメモリ使用量も増加します。

RobustExperimentalDesign([acq1, acq2, ...], risk=...) は
各シナリオの既存獲得関数を同じ候補に適用し、最終軸を集約します。
省略時は最悪ケース、risk には既存の robotorchan.objectives.risk の集約器を渡せます。
すべての効用を同じ線形尺度で定義し、各シナリオの物理的実行可能性は別途保証します。
scenario_utilities(X) で集約前の各スコアも確認できます。
既存 optimize_acqf を使用できます。
[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb) で
有限仮説更新・追加測定費用を伴う先読み・事前重みの異なる設計を比較します。

## シミュレーション・物理モデルとの連携

`robotorchan.acquisition.active_learning.simulation_design` の `make_simulation_likelihood` は単一設計・単一パラメータの共同 Gaussian 観測モデルを既存 BED のバッチ形式に変換します。`make_calibration_likelihood` は既存 GaussianCalibration の条件付き不一致と新規測定ノイズを利用します。`sample_gaussian_observations` にはイベント全体の固定標準正規乱数を渡します。外部デジタルツイン、介入モデル、時系列ソルバはユーザーのコールバックで接続し、非微分可能なら勾配不要の最適化を選択します。専用依存関係や自動 SBI 推論は追加しません。Notebook 35 の第25節を参照してください。

## BED 手法選択と統合

| 目的 | 推奨 API | 主な条件 |
| --- | --- | --- |
| パラメータ全体の情報 | qGaussianParameterInformationGain | 線形 Gaussian または局所近似 |
| 特定方向・予測分散 | qGaussianOptimalDesign | A/E/c/G/I |
| 一般尤度の情報 | qBayesianInformationGain | NMC/PCE、評価可能な尤度 |
| 事後提案を利用 | qVariationalBayesianInformationGain | 外部で用意した正規化提案 |
| モデル識別・非線形 QoI | qGoalOrientedInformationGain | 有限粒子 |
| 意思決定 | qExpectedValueOfSampleInformation | 有限終端行動 |
| 適応的な追加実験 | qTwoStageExpectedValueOfSampleInformation | 有限候補、条件付き独立 |
| 費用・頑健性 | ExperimentalDesignCost / RobustExperimentalDesign | 同一線形効用尺度 |

外部パラメータ事後を使う獲得関数は通常の GP 学習を要求しません。
create_acquisition またはクラスを直接使用し、既存 optimize_acqf へ渡します。
Study の標準 GP 自動学習が外部事後を自動更新するわけではありません。
観測後は利用者が事後を更新し、獲得関数を再構築します。
シミュレーション用補助関数は simulation_design モジュールから直接利用します。
異なる効用の生スコアを直接比較せず、共通の終端損失や情報量で評価します。

### 検証結果と適用限界

[Notebook 35](../../../examples/notebooks/35_regression_active_learning.ipynb) の第18–26節で
BEDの各手法を確認できます。定量評価の再現手順と結果は
[Benchmark README](../../../benchmarks/README.md) に記載しています。
合成問題の少数シードによる結果であり、実測設備への性能保証ではありません。
二段階・ロバスト設計の比較では非ランダム手法が同じ条件を選択したため、
この初期問題だけでは先読み・頑健化の固有の効果を識別できません。
外部シミュレータとの直接接続、尤度不要の推論、任意長の適応方策は対象外です。

追加の識別用合成問題では、貪欲設計と二段階設計が異なる第一実験を選ぶ条件を用意し、
全観測結果の列挙と獲得関数値を照合します。ロバスト設計では共通の名目事前に基づく
終端行動を固定し、真の事前が異なる場合の正解率を比較します。
これは有限の事前シナリオに対する第一実験の比較であり、頑健な多段階方策の証明ではありません。
追加問題のCI検証では、二段階先読みで純効用が0.7545から0.88へ、ロバスト設計で
最悪条件の正解率が2/7から3/7へ改善しました。合成有限問題での結果です。

### 既存手法との使い分けと実装境界

Gaussian particle EIG は Gaussian 尤度に特化したベクトル化実装として残し、
一般尤度の目的指向 EIG と使い分けます。局所感度に基づく Gaussian 実験計画は
GP予測の EPIG や汎関数分散削減とは学習対象と仮定が異なります。
Gaussian 専用と一般尤度の事後重み更新は既存の異なる引数契約を維持します。
新たな専用 Optimizer、Study、Registry は必要ありません。
シミュレーション補助関数は獲得関数ではないため Registry の対象外です。

変分提案の学習や外部事後分布の推論・更新は利用者が担当します。
一般的な連続分布曖昧性集合に対する頑健最適化には対応していません。
変分推定量の比較や実測データでの大規模評価は今後の検証課題です。
定量評価の記録は [Benchmark README](../../../benchmarks/README.md) を参照してください。
Notebook のスキーマ検証と個別の実行検証は区別します。
