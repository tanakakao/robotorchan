# Gaussian Process：数式が実装される経路を読む

## この章で学ぶこと

[GPのTheory](../theory/02_gaussian_process.md)で学んだ事前分布、観測への条件付け、周辺尤度が、
どのクラスとメソッドで計算されるかを追います。
対象は単一タスク・単一出力のGaussian観測モデルです。
数式の導出はTheoryの2.4・2.6・2.11・2.12節を参照してください。
ここでは、その構成要素と実際の計算処理を対応付けます。

処理は、確率モデルの構成、学習目的によるパラメータ更新、
固定したパラメータのもとでの条件付けに分かれます。
robotorchanはデータ保持と学習の共通入口を追加し、
GPの確率モデルと推論はBoTorch・GPyTorchへ委譲します。

## 1. 数式に対応するオブジェクト

Theoryと同じく、学習入力を $X$、観測を $y$、予測入力を $X_*$、
平均を $m$、カーネルを $k$、ノイズを加えた訓練共分散を $K_y$ と書きます。
次の対応は、入出力変換後のモデル内部の座標と応答スケールで読みます。

| Theory上の構成要素 | 計算を担当する実装 |
| --- | --- |
| 事前平均 $m(X)$ | `SingleTaskGP.forward()`が`mean_module`を評価 |
| 事前共分散 $K_{XX}$・$K_{*X}$・$K_{**}$ | `covar_module`が入力間のカーネルを評価 |
| 観測共分散 $K_y$ | Gaussian likelihoodが潜在共分散へ観測ノイズを加算 |
| 周辺対数尤度 | `ExactMarginalLogLikelihood.forward()`と`MultivariateNormal.log_prob()` |
| 観測残差への $K_y^{-1}$ の作用 | `DefaultPredictionStrategy._mean_cache()`内の`solve()` |
| 条件付き平均・共分散 | `exact_predictive_mean()`・`exact_predictive_covar()` |
| 元の応答スケールの分布 | `Standardize.untransform_posterior()` |

平均とカーネルは事前分布を作り、likelihoodが観測モデルを加えます。
条件付き平均・共分散を求めるのは、それらを利用するGPyTorchの予測処理です。
`posterior()`という入口だけを見ても、この責務の違いは分かりません。
以下で、モデルの構成から条件付けまでを順に追います。

## 2. クラス構造とrobotorchanの拡張

入口の[SingleTaskGP][wrapper]は、
`SingleTaskGP(FittableExactGPModelMixin, BoTorchSingleTaskGP)`と定義されています。
ここで`BoTorchSingleTaskGP`は、BoTorchの`SingleTaskGP`のimport時の別名です。
robotorchan側では`forward()`と`posterior()`を上書きしていません。

継承関係のうち、本章の処理に関係する部分は次のとおりです。

| クラス | 継承先と役割 |
| --- | --- |
| `FittableExactGPModelMixin` | `ExactGPModelMixin`を拡張し、学習入口を追加 |
| `ExactGPModelMixin` | `SupervisedTrainingDataMixin`・`ModelTrainingMixin`を継承し、MLLを構成 |
| `SupervisedTrainingDataMixin` | `RawDataMixin`を継承し、入力・応答・観測分散の保持を共通化 |
| BoTorchの`SingleTaskGP` | `BatchedMultiOutputGPyTorchModel`・GPyTorchの`ExactGP`などを継承 |

[共通mixin][base]は、データ保持と学習への接続を提供します。
事前平均・カーネル・likelihoodの構成は[BoTorchモデル][b-gp]、
条件付けは[GPyTorchのモデル群][g-models]が担当します。
この継承によって、robotorchanが独自のGP推論式を持たずに共通機能を追加できます。

### 元データと推論用データを分ける

コンストラクタは、親モデルを初期化する前に`train_X`・`train_Y`・
任意の`train_Yvar`を`detach().clone()`します。
親へは元の引数を渡し、初期化後にコピーを`_store_supervised_training_data()`へ渡します。
親の変換処理による変更から、呼び出し時点のデータを分離するためです。

`RawDataMixin._store_raw_tensor()`は、コピーを非永続bufferとして登録します。
そのためdtype・deviceの変更には追従しますが、`state_dict`には含まれません。
`raw_train_X`・`raw_train_Y`・`raw_train_Yvar`は、この保存先への参照です。

これらは、`condition_on_observations()`や`fantasize()`の後の
最新の訓練状態へ書き換えるためのデータではありません。
条件付けに使われる状態は、上流モデルの`train_inputs`・`train_targets`です。
元データの来歴と、現在の推論状態を区別する設計です。

## 3. 事前分布と観測モデルを組み立てる

BoTorchの`SingleTaskGP.__init__()`は、入力形状の検証、入出力変換、
likelihood・平均・カーネルの設定を行います。
この初期化の中で、`ExactGP`へ訓練入力・訓練応答・likelihoodを登録します。
モデルの構成だけでは、パラメータの最適化は実行されません。

### 平均・カーネル・ノイズの構成

BoTorch 0.18.1の既定平均は`ConstantMean`です。
既定カーネルは`get_covar_module_with_dim_scaled_prior()`が作るARD RBFで、
長さ尺度に入力次元に応じた事前分布と下限制約を置きます。
常に独立した`ScaleKernel`が付く構成ではありません。
これらの部品は、親へ渡された`mean_module`・`covar_module`によって置き換わります。

likelihoodが指定されていない場合、`train_Yvar`がなければ
`get_gaussian_likelihood_with_lognormal_prior()`が作る`GaussianLikelihood`を使い、
観測ノイズ分散も学習対象になります。
`train_Yvar`があれば`FixedNoiseGaussianLikelihood`へ既知分散を渡します。
この量は標準偏差ではなく分散であり、Theory 2.4節のノイズ共分散に対応します。
部品生成の詳細は[BoTorchのGP部品][b-utils]の`gpytorch_modules.py`にあります。

### 変換後の座標で計算し、元の尺度へ戻す

既定の出力変換は[Standardize][b-transforms]です。
実装は`models/transforms/outcome.py`にあります。
`Standardize.forward()`は、観測を中心化して標準偏差で割り、
既知の観測分散があれば標準偏差の二乗で割ります。
平均と分散では変換の係数が異なるため、応答だけを変えて分散を放置しません。
観測が一つの場合や標準偏差が小さすぎる場合は、尺度に1を使う処理もあります。

予測の最後に`untransform_posterior()`が平均と共分散を逆変換します。
このため、モデル内部の訓練応答と、外へ返る予測分布の応答スケールは異なり得ます。
rawデータのコピーを別に保持することは、この違いを追ううえでも意味があります。

入力変換は、出力標準化とは別の部品です。
`input_transform`がなければ、入力を自動で単位箱へ正規化する処理は追加されません。
`SingleTaskGP.forward()`は学習時に入力変換を適用し、
予測時の変換は`posterior()`側が担当します。

## 4. 周辺尤度の数式から学習処理へ

`ExactGPModelMixin.make_mll()`は、
`ExactMarginalLogLikelihood(self.likelihood, self)`を構成します。
このメソッドは、数式の計算や最適化を自ら実行するものではありません。

GPyTorchの`mlls/exact_marginal_log_likelihood.py`にある
[ExactMarginalLogLikelihood.forward()][g-mll]は、潜在関数の分布へ
likelihoodを適用し、観測の周辺分布を作って`log_prob(target)`を呼びます。
Theory 2.11節で潜在関数を積分して得たGaussian分布が、この観測分布に対応します。
学習モードの`ExactGP.__call__()`は訓練入力に対する事前分布を返すため、
学習目的を計算するときに事後分布を再びlikelihoodへ渡す構造ではありません。

`distributions/multivariate_normal.py`の
[MultivariateNormal.log_prob()][g-dist]の線形演算子を使う経路では、
観測残差を右辺として`inv_quad_logdet()`を呼びます。
これがTheoryの二次形式と対数行列式を計算し、正規化定数と合わせる箇所です。
この演算を提供するのは[linear_operator][lin-op]であり、
実装は`operators/_linear_operator.py`にあります。
robotorchanが逆行列や行列式を直接計算しているわけではありません。

その後、MLLの`_add_other_terms()`が登録済みの追加損失と対数事前分布を加え、
`forward()`がデータ数で割ります。
したがって、その返り値はTheoryの対数尤度の総和そのものとは異なります。
既定の長さ尺度・ノイズ事前分布を使えば、学習目的にはその対数確率も含まれます。

`FittableExactGPModelMixin.fit()`は、`supports_fit`を確認してから
`fit_gpytorch_mll(self.make_mll(), optimizer_kwargs=...)`へ委譲します。
[BoTorchのfitting][b-fit]は学習目的の型などに応じて処理を選び、
標準Exact MLLでは既定のSciPy経路で負のMLLを最小化します。
警告や失敗に応じた再試行も上流の責務です。
robotorchanの`fit()`は返り値を保持せず、`None`を返します。

学習入口は意図的にopt-inです。
`FittableExactGPModelMixin.__init_subclass__()`は、subclassが
`supports_fit`を明示しなければ`False`へ戻します。
標準の`SingleTaskGP`は`True`を宣言しますが、特殊な学習目的を持つ派生モデルへ
Exact MLLによる学習を無条件に引き継がせない設計です。
`supports_mll`と`supports_fit`は、それぞれ目的の構成と学習入口の利用可否を表します。

## 5. 事前分布から条件付き分布へ進む呼び出し経路

予測の入口は、継承した`BatchedMultiOutputGPyTorchModel.posterior()`です。
[BoTorchのGPyTorch接続部][b-gpt]とGPyTorchの`exact_gp.py`を続けて読むと、
次の順序で処理が進みます。

```text
BatchedMultiOutputGPyTorchModel.posterior()
  → 評価モードへ切り替え、予測入力を変換
  → self(X)：ExactGP.__call__()による観測への条件付け
      → 訓練側のprediction strategyを必要時に構成
      → 事前平均と訓練・予測間の共分散を構成
      → exact_prediction()で条件付き平均・共分散を計算
  → _apply_noise()で必要な観測ノイズを加算
  → GPyTorchPosteriorへ格納
  → 出力変換の逆変換、任意のposterior_transform
```

### forward()だけでは条件付けにならない理由

BoTorchの`SingleTaskGP.forward()`は、`mean_module(x)`と`covar_module(x)`から
`MultivariateNormal`を作ります。この処理だけなら事前分布です。
評価時の`self(X)`では、GPyTorchの`ExactGP.__call__()`が介在し、
訓練データに条件付けた分布を返します。
同じモデルでも、`forward()`の直接評価と`posterior()`を同じ処理とはみなしません。

`ExactGP.__call__()`は、訓練側のキャッシュがなければprediction strategyを作り、
学習・予測間の共分散を`exact_prediction()`へ渡します。
標準経路の`DefaultPredictionStrategy`は、
GPyTorchの`models/exact_prediction_strategies.py`にあります。

### 平均と共分散のどの項を計算するか

`_mean_cache()`はlikelihoodを加えた訓練分布を作り、
中心化した訓練応答を右辺とする`solve()`の結果を保存します。
これはTheory 2.6節の $K_y^{-1}(y-m(X))$ に対応します。
`exact_predictive_mean()`は、そのキャッシュへ $K_{*X}$ を作用させ、
予測点の事前平均を加えます。
訓練データだけで決まる項を再利用することで、予測点ごとの解き直しを避けます。

`exact_predictive_covar()`は、事前共分散 $K_{**}$ から条件付けの補正を引きます。
`fast_pred_var`が無効な経路では、訓練・予測間の共分散を右辺にして`solve()`し、
その結果と逆向きの共分散を掛けて補正を構成します。
有効な経路では、キャッシュされた逆ルート分解に基づいて補正を計算します。

この線形方程式と共分散補正が、Theoryの予測式を実現する処理です。
条件付けの式をrobotorchan側で再実装しているわけではありません。

### 潜在関数とノイズ付き観測の分布を分ける

`posterior()`内の`_apply_noise()`は、潜在関数の条件付き分布を受け取り、
必要な場合にlikelihoodで観測ノイズを加えます。
これはTheory 2.8節の、潜在関数の分散と将来観測の分散の違いに対応します。
既知の訓練分散を持つだけで、未知の場所のノイズ分散が推定されるわけではありません。

BoTorch 0.18.1のfixed-noise経路では、ノイズ追加を`True`とした場合に
訓練分散の平均を使います。Tensorが指定された場合は、それをlikelihoodへ渡します。
この処理は出力の逆変換より前なので、Tensorはモデル内部の応答スケールの分散です。
引数・形状の詳細は上流の`posterior()`の定義を参照してください。

最後に`GPyTorchPosterior`が同時分布を保持します。
その`variance`は共分散の対角成分であり、候補間の依存をすべて表す量ではありません。
内部では線形演算子による共分散表現を保てる一方、
`distribution.covariance_matrix`を取り出すと密行列の実体化が必要になる場合があります。

## 6. 数値計算の設計と適用範囲

Theory 2.12節では、小規模な密行列に対するCholesky分解を説明しています。
実装の「Exact GP」は推論モデルの区分であり、
全ての行列計算が常に密行列Choleskyに固定されるという意味ではありません。
GPyTorchとlinear_operatorの設定・行列サイズによって、
`solve()`・`inv_quad_logdet()`・逆ルート分解の計算経路が変わります。

BoTorchの`gpt_posterior_settings()`は、`fast_pred_var`が既定の設定である場合に
それを有効化します。したがって、予測共分散は逆ルートのキャッシュを使う経路も含めて
読む必要があります。数値安定化のjitterは、測定過程を表す観測ノイズとは目的が異なります。

このモデルは、点推定したハイパーパラメータを固定して条件付けます。
パラメータの不確実性を積分するFully Bayesianモデルとは異なります。
また、このExact MLLをVariational GPのELBOやDeepGPの学習目的へ一律に適用できません。
学習が終了したことも、大域最適性や予測の較正を保証するものではありません。

## 7. 自己回帰GPの入力構成と時間整合性

理論2.17節に対応する処理はGPモデルの置き換えではなく、入力・教師データの構成です。
既存GPの学習・条件付けを再利用します。

| API | 実装責務 |
| --- | --- |
| autoregressive_features | 観測ステップラグから教師不要の特徴量を生成 |
| autoregressive_rows | 同じ特徴量生成経路に正のホライズンの教師を追加 |
| elapsed_autoregressive_features | 実時間ラグで最新の利用可能観測を検索 |
| elapsed_autoregressive_rows | 実時間ホライズンに対応する観測教師を追加 |
| distributed_lag_features | 固定基底でラグ履歴を射影 |
| score_lag_candidates | 共通教師・共通時間分割でMSE比較 |

### 観測ステップ・実時間・来歴

[autoregression.py](../../src/robotorchan/temporal/autoregression.py)は系列IDごとに
時刻順序を検査し、応答・外生変数の指定ラグを独立に取得します。
ラグ0は意思決定行です。観測の利用可能時刻が意思決定時刻より後なら除外します。
応答列数p、外生列数rの場合、入力次元は応答ラグ数×pと外生ラグ数×rの和です。
列順はラグ優先・チャネル順で、教師はホライズン優先・応答列順です。
AutoregressiveDataのX、Y、decision_rows、target_rowsは特徴量、教師、意思決定行、教師行を表します。
教師不要の入力生成は最後の意思決定行まで取得できます。

[elapsed_autoregression.py](../../src/robotorchan/temporal/elapsed_autoregression.py)は
応答のas-of検索を再利用し、独立した外生観測時刻を扱います。
各ラグの要求時刻以前で、意思決定時刻までに利用可能な最新の有限行を取得します。
同時刻の候補が複数あれば最初の該当行です。古さの上限を指定できます。
予定値の外生入力は対象時刻より前に利用可能でも構いません。
実時間版は単一系列用です。教師は名目時刻以降、許容幅内の最初の観測であり、
教師が欠損でも後続で自動補完しません。暗黙補間は行いません。

### 分割・分布ラグ・ラグ選択

全ホライズンの実際の教師時刻・利用可能時刻の最大値をtarget_rowsから求め、
Rolling Origin分割へ渡します。学習分割の起点以降に利用可能となる教師は学習から除外します。
標準化などのデータ依存前処理も各学習分割で推定します。

[lag_design.py](../../src/robotorchan/temporal/lag_design.py)の射影は
履歴の末尾2軸をラグ・チャネルとし、基底成分優先・チャネル順で出力します。
基底を自動学習・正規化する処理はありません。ラグ候補比較は共通意思決定行に揃え、
教師行と教師値の一致を検査します。各分割の学習データと評価入力だけを予測関数へ渡し、
有限で教師と同形状の予測を要求します。予測関数が外部の未来データを参照しないことは利用者の責務です。

### GP・獲得関数との接続

標準GP、独立多出力GP、Mixed GPは特徴量を通常の入力として受け取ります。
Mixedのカテゴリ列番号はラグ展開後の列番号です。
独立多出力モデルはホライズン間相関を学習しません。
候補最適化では操作不能な履歴を固定し、操作可能列のみ探索します。
同一履歴のq-batchは代替・並列候補であり、制御軌跡ではありません。
再帰予測の不確実性伝播はこの特徴量生成の責務外です。

形状確認、学習・予測・可視化・ラグ選択・分布ラグ・実時間NARX・多出力・
Mixed候補提案は[Notebook 73](../../examples/notebooks/73_gp_narx.ipynb)を参照してください。
契約テストは[自己回帰](../../tests/temporal/test_autoregression.py)と
[ラグ設計](../../tests/temporal/test_lag_design.py)にあります。

## 8. 状態空間GPと非線形状態推定の実装

理論2.18節に対応します。汎用推論とモデルの責務を分離し、
BoTorchのModel、GPyTorchPosterior、既存のGP遷移モデルを再利用します。

| API | 主な責務 |
| --- | --- |
| matern_state_space | 半整数Matérnの連続ドリフト・定常共分散・観測射影・拡散 |
| LinearStateSpace.discretize | 任意の非負時間間隔の遷移・プロセス共分散 |
| kalman_filter | 観測更新、欠損スキップ、Innovation尤度 |
| kalman_smoother | RTSによる全観測条件付き状態の周辺モーメント |
| StateSpaceMaternGP | 学習・時間入力の同時Gaussian事後分布 |
| bootstrap_particle_filter | 汎用の非線形・非Gaussian逐次推論 |
| GPStateSpaceModel | 学習済みGPの近似遷移と既知線形観測モデルの接続 |

### 連続時間と線形推論

[state_space.py](../../src/robotorchan/temporal/state_space.py)はMatérn 1/2、3/2、5/2の
状態を関数値と時間微分で構成します。状態次元は順に1、2、3です。
パラメータは正のスカラーTensorでdtype/deviceを揃えます。
時間間隔に応じた行列指数により不規則時刻へ対応します。
ドリフトと時間間隔の積の行列ノルムが0.5未満で拡散がある場合はVan Loan法、
その他の場合は定常共分散の差を利用します。半正定値への強制射影は行いません。
極端な時間スケール・分散の組み合わせでは正規化と倍精度を検討してください。

[kalman.py](../../src/robotorchan/temporal/kalman.py)はスカラーの中心化観測を処理します。
通常は厳密な昇順時刻が必要です。重複時刻を許すオプションは同一潜在状態への独立観測を意味します。
NaNは欠損として予測のみ行い、無限値は拒否します。
ノイズは正のスカラーまたは観測ごとの分散ベクトルです。
Joseph更新を利用し、状態平均・共分散を全時点保存します。
KalmanResultのpredicted_mean / filtered_meanは(n, state_dim)、
対応する共分散とtransitionsは(n, state_dim, state_dim)です。
log_likelihoodは観測済み行のInnovation尤度の和です。
Smootherはこの結果を逆順に処理します。オンライン時点の特徴量に使う場合は
Filterを選択し、ハイパーパラメータの推定時点も管理してください。

### BoTorchモデルと学習

[models/temporal/state_space.py](../../src/robotorchan/models/temporal/state_space.py)の
StateSpaceMaternGPは単一時間列・単一応答列の学習Tensorを受け取ります。
train_Yvarがない場合は定数ノイズ分散を学習し、指定時は固定異分散として扱います。
初期値は観測の分散・平均と時間範囲から構成でき、任意の正の初期値も指定できます。
正のパラメータは対数空間のParameterです。fitはAdamでInnovation負対数尤度を
最小化し、最良の有限反復点を保持します。GPyTorchのmake_mllは提供しません。
学習前にも初期パラメータでの条件付き推論が可能です。
元データの保持は共通のSupervisedTrainingDataMixinを利用します。

[state_posterior.py](../../src/robotorchan/temporal/state_posterior.py)には
全候補が最後の学習時刻以降の場合の低ランク状態補正と、
過去時刻を含む場合の統合時間軸・RTS交差共分散の二つの経路があります。
いずれも候補時刻の並び順を保持し、候補間の共分散を含むGaussian分布を返します。
GPyTorchのMultivariateNormalとBoTorchのGPyTorchPosteriorに接続するため
通常のGaussianサンプラーが利用できます。重複候補の潜在共分散は特異になり得ます。
サンプル時の数値処理は上流の線形代数に従います。
入力の形状は(..., q, 1)、平均と分散は(..., q, 1)、同時共分散は(..., q, q)です。
固定訓練ノイズから未来観測のノイズを推定することはできないため、
固定ノイズモデルで観測予測が必要なら明示的に予測ノイズTensorを与えます。
予測ノイズTensorは元の応答単位の分散です。

### 非線形推論とGP遷移

[particle_filter.py](../../src/robotorchan/temporal/particle_filter.py)は初期粒子(P, d)と
観測(n, m)を受け取り、遷移関数と観測対数尤度を呼び出します。
初期粒子は観測行0の事前分布です。遷移は行iからi+1に進みます。
全欠損行では観測尤度を評価せず、部分欠損の処理は観測関数が担います。
対数重みの正規化にlogsumexpを使い、ESSが閾値未満のときmultinomialで再サンプリングします。
返すparticlesは(n, P, d)、weightsは(n, P)、effective_sample_sizeは(n,)です。
各時点の返却粒子・重みは再サンプリング前の条件付き分布です。
共分散は重み付き母共分散です。粒子推論は非微分のため、尤度推定値を
そのまま勾配学習に利用する契約ではありません。

[gpssm.py](../../src/robotorchan/models/temporal/gpssm.py)のGPStateSpaceModelは
学習済みのBoTorch遷移GPを保持します。入力は状態と操作、出力は次状態です。
GPの出力数と状態次元が一致し、モデルbatchは空であることを要求します。
各粒子をq=1のt-batchとして遷移GPへ渡し、潜在予測の平均と周辺分散を使用します。
既知のプロセスノイズ分散を加えて各チャネルを独立にサンプリングする近似です。
観測モデルは既知の線形射影と対角Gaussianノイズで、部分欠損チャネルを尤度から外します。
controlsは(n-1, control_dim)で、行iはiからi+1への操作です。
未知状態と遷移GPの同時学習、関数共有による時刻間相関、遷移出力相関の伝播は提供しません。

### 獲得関数・適用範囲と検証

状態空間Matérn GPはLogEI、qLogEI、qPosteriorVarianceと通常の候補最適化に接続します。
時間が操作不能なら候補範囲は選択可能な将来観測時刻に限定します。
非線形GP状態遷移の候補提案は学習済み遷移GPを直接利用する方法があり、
推定状態の平均を固定する場合は状態不確実性を積分していないことに注意してください。
制御軌跡の最適化や安定性保証とは別です。
現在の状態空間GPは単一時間入力、単一出力、学習batchなしです。
状態キャッシュ、条件付き更新、fantasize、正式なFactory登録は対象外です。
密行列GPとの一致は[状態空間テスト](../../tests/temporal/test_state_space.py)と
[モデルテスト](../../tests/temporal/test_state_space_model.py)、
非線形推論と微小時間間隔は[粒子テスト](../../tests/temporal/test_particle_filter.py)で検証します。
詳細な実行手順・可視化・候補提案は[Notebook 74](../../examples/notebooks/74_state_space_gp.ipynb)を参照してください。


## 9. 多出力・時空間GPの実装を読む

### 9.1 データ表現とモデルの選択

[多出力データ変換](../../src/robotorchan/temporal/multi_output.py)は
入力座標と出力の観測集合を整理する担当です。
`temporal_task_rows` は `X: (n,d)` と `Y: (n,m)` の有限観測だけを
行優先で取り出し、最終列に元の出力番号を追加します。
`asynchronous_task_rows` は出力ごとの異なる観測スケジュールを
タスク順に連結し、補間や時刻の丸めは行いません。

| 結果 | 形状・意味 |
| --- | --- |
| X | (N,d+1)、最終列はゼロ始まりのタスク番号 |
| Y | (N,1)、観測済み応答 |
| Yvar | (N,1) または None、観測ノイズ分散 |
| rows | (N,)、元の観測行番号 |
| tasks | (N,)、元の出力番号 |

非同期入力の rows はタスク内の行番号です。
観測が全くない出力を自動的に学習したことにはなりません。
タスク番号は設計変数ではなく構造的な列なので、
連続最適化や無条件の入力正規化から除外する必要があります。

| データ | 実装 | 予測の契約 |
| --- | --- | --- |
| 独立多出力 | SingleTaskGP | (...,q,m)、出力独立 |
| 非同期・共通入力カーネル | MultiTaskGP / MixedMultiTaskGP | タスク列なしの候補から多出力 |
| 非同期・複数入力カーネル | LMC + SingleTaskGP | 明示的タスク行のスカラーGP |
| LMC同時多目的 | LongFormatMultiOutputGP | (...,q,m) |
| 完全ブロック | KroneckerMultiTaskGP | (...,q,m) |
| 欠損直積格子 | LatentKroneckerGP | 空間・時間の直積 |
| 任意時空間点 | 時空間カーネル + SingleTaskGP | 通常の候補点 |
| 固定チャネル・長い時系列 | MultiOutputStateSpaceMaternGP | (...,q,m) |

### 9.2 ICMとLMCの実装境界

[既存多タスクモデル](../../src/robotorchan/models/standard/multitask.py)は
BoTorchのタスク共分散と入力共分散を利用します。
時間カーネルは covar_module、完全ブロックモデルでは data_covar_module
に渡す責務を持ちます。Mixedモデルではカテゴリ入力と構造的タスク列は別です。
MultiTaskGPの上流タスク共分散の制約を尊重し、任意符号の相関が
必要な場合にはLMCを比較します。

[make_lmc_kernel](../../src/robotorchan/temporal/coregionalization.py)は
各入力カーネルと独立したGPyTorch IndexKernelの積を加算します。
num_tasks、task_dim、ranks はそれぞれ出力数、構造列、各因子のランクです。
入力カーネルの active_dims はタスク列を含めず、独立のインスタンスを渡します。
LMCをMultiTaskGPに追加するとタスク共分散を二重に適用するため、
明示的タスク列のSingleTaskGPと組み合わせます。

[LongFormatMultiOutputGP](../../src/robotorchan/models/temporal/lmc.py)は
学習済みスカラーGPの予測インターフェースを変換します。
候補 (...,q,d) を点優先の (...,q*m,d+1) に展開し、既存モデルから
同時共分散を取得します。その共分散を保持したまま
MultitaskMultivariateNormalに変換するので出力を独立化しません。
学習の担当は元モデルです。output_indices は出力の順番を指定するもので、
元タスクIDそのものとは区別します。条件付き更新やfantasizeは未対応です。

### 9.3 時空間カーネルと格子推論

[make_spatiotemporal_kernel](../../src/robotorchan/temporal/spatiotemporal.py)
は時間列と空間列の active_dims を分離して、product、sum、sum_product を
ネイティブカーネルとして組み立てます。カテゴリカーネルとの積にも接続できます。
この構成自体は格子構造を要求しません。

[space_time_grid](../../src/robotorchan/temporal/grid.py)は
任意の観測済み (space,time,value) を正確な座標一致によって
X:(n_s,d)、T:(n_t,1)、Y:(n_s,n_t) に配置します。
未観測セルはNaN、重複座標ペアはエラーです。spatial_rows と time_rows
から元の観測に戻せます。全欠損の軸座標は訓練から除外し、予測座標にします。

[LatentKroneckerGP](../../src/robotorchan/models/structured/latent_kronecker.py)
は上流のマスク付きKronecker推論とpathwise samplingを再利用します。
時間と空間のカーネルは covar_module_T と covar_module_X に対応します。
平均と分散の非バッチ形状は (q_space*q_time,)、サンプルは
(sample,q_space,q_time) です。空間優先でreshapeする可視化と、
通常の多出力Posteriorを混同しないでください。
既定Standardizeの元尺度への復元は既存ラッパーの責務です。

### 9.4 多変量状態空間推論

[状態空間下層関数](../../src/robotorchan/temporal/multivariate_state.py)は
以下を担当します。

| API | 責務 |
| --- | --- |
| coregionalized_state_space | 独立潜在状態のブロック対角結合、観測行列 |
| multivariate_kalman_filter | 部分観測のInnovation、Joseph更新、対数尤度 |
| kalman_smoother | 既存RTSによる平滑化状態 |
| multivariate_future_moments | 最終状態から未来の同時平均・共分散 |
| multivariate_smoothed_moments | 任意時刻を統合し、RTS交差共分散を復元 |

観測は (n,m)、ノイズ分散はスカラー、(m,) または (n,m)。
相関を持つ観測ノイズは現在の対象外です。欠損チャネルを選択して
更新し、全欠損時刻では予測のみを行います。時間は同一単位・dtype・device
で管理し、不規則間隔を実際の時間差で離散化します。
未来・平滑化の同時共分散は点優先で (...,q*m,q*m) です。

[MultiOutputStateSpaceMaternGP](../../src/robotorchan/models/temporal/multivariate_state.py)
は上記をBoTorch Modelに接続します。訓練入力は (n,1)、
応答は (n,m)、各出力に最低一つの有限観測が必要です。
nus は潜在成分ごとの半整数Matérn平滑度、lengthscales は正の相関長、
mixing は (m,R) の混合係数、learn_mixing は学習可否です。
shared_lengthscale=True では全nusが同一であり、初期相関長は (1,) です。
共有パラメータは予測時にR成分へ展開されます。
単位潜在分散・混合係数による振幅・出力別平均の組で尤度を構成します。
fit はAdamによるInnovation尤度最適化、posterior はネイティブ
GPyTorchPosteriorを返す担当です。固定訓練ノイズでは将来観測ノイズを
明示する必要があります。条件付きモデル更新・fantasize・状態キャッシュは未対応です。

固定空間共分散のCholesky因子を混合行列に指定して固定し、
同一平滑度・共有相関長を利用すれば分離可能な有限地点モデルになります。
任意の新規地点への空間補間はこのモデルの責務ではありません。
その用途では時空間カーネルGPまたは格子モデルを比較します。

### 9.5 BO・ALとの接続と検証

通常の多出力Posteriorを返すモデルはスカラー化LogEI、qLogEHVI、
出力番号を指定するqPosteriorVarianceへ接続できます。
Mixed LMCでは時刻を固定し、カテゴリごとの固定特徴集合と連続変数を
既存Mixed Optimizerへ渡します。q>1では逐次候補提案となり、
全カテゴリ割当ての同時探索とは区別します。
qPosteriorVarianceとqPosteriorStdはPending Pointsを含む周辺分散平均を
評価しますが、候補多様性や観測後の情報利得は直接評価しません。

数値検証は[時空間・ICMテスト](../../tests/temporal/test_spatiotemporal.py)、
[LMCテスト](../../tests/temporal/test_coregionalization.py)、
[格子テスト](../../tests/temporal/test_space_time_grid.py)、
[状態推論テスト](../../tests/temporal/test_multivariate_state.py)、
[状態モデルテスト](../../tests/temporal/test_multivariate_state_model.py)、
[LMC多出力テスト](../../tests/temporal/test_lmc_multioutput.py)、
[Mixedテスト](../../tests/temporal/test_mixed_spatiotemporal.py)に分けています。
予測可視化・数値照合・候補提案の実行例は
[Notebook 75](../../examples/notebooks/75_multioutput_spatiotemporal_gp.ipynb)を参照してください。
正式なFactory・Capability Registry統合は後続の統合段階で扱います。


## 10. ロバスト時系列GP・観測不確実性の実装

### 10.1 既存モデルを時間入力に接続する

[Student-tモデル](../../src/robotorchan/models/robust/student_t.py)と
[Contaminatedモデル](../../src/robotorchan/models/robust/contaminated.py)は、
既存変分GPと尤度・ELBOを保持し、covar_module に任意の入力カーネルを
指定する責務を持ちます。Mixed単一出力では cont_kernel_factory を指定します。
Long形式の多タスクモデルではタスク列を含む完全なLMC共分散を渡せます。
時間列の active_dims とカテゴリ列・タスク列は混同しません。
重い裾を持つのは観測尤度であり、返される潜在PosteriorはGaussianです。

[Joint Heteroskedasticモデル](../../src/robotorchan/models/robust/joint_heteroskedastic.py)
では response_model と noise_model が独立した変分GPです。
covar_module と noise_covar_module、Mixed版では二つの連続カーネルFactoryを
独立に指定できます。predicted_noise は対数分散の事後平均と分散から
期待観測分散を求めます。潜在予測と観測値予測を同一視しないでください。

### 10.2 相関観測ノイズと状態空間GP

[多変量状態推論](../../src/robotorchan/temporal/multivariate_state.py)の
multivariate_kalman_filter は対角 noise_variance に追加の
noise_covariance を加えます。後者は (m,m) または (n,m,m) の半正定値行列です。
部分観測では対応する部分行列のみ選択します。
multivariate_smoothed_moments は訓練共分散を同様に受け取り、
projection に別の出力写像を指定できます。訓練時の観測写像は変えません。

[MultiOutputStateSpaceMaternGP](../../src/robotorchan/models/temporal/multivariate_state.py)
の noise_factor:(m,r) は追加白色共分散 LL^T を生成します。
learn_noise_factor の既定値は False です。既知の対角分散と追加相関因子を
混同しないよう、noise_covariance は後者のみを返します。
固定訓練分散の場合、将来の対角分散は明示的に指定します。
観測Posteriorでは出力選択に応じた相関共分散を候補ごとに加えます。

### 10.3 時間相関誤差の分離

[観測状態の結合](../../src/robotorchan/temporal/observation_noise.py)は
信号状態と誤差状態を独立なブロック対角状態へ結合します。
correlated_observation_state は観測用システム、信号射影、誤差射影を返します。
filter_correlated_observations は既存多変量Filterへ委譲し、
observation_component_moments は状態の周辺モーメントから
信号・誤差の同時モーメントを取り出します。
成分間の事後共分散も返ることが重要です。

[ColoredNoiseStateSpaceGP](../../src/robotorchan/models/temporal/colored_noise.py)は
既存単一出力Matérn状態空間モデルの学習を再利用します。
error_lengthscale、error_variance、error_nu は誤差カーネルを定義し、
learn_error により校正値の固定または学習を選びます。
[MultiOutputColoredNoiseStateSpaceGP](../../src/robotorchan/models/temporal/multioutput_colored_noise.py)
は error_lengthscales:(r,)、error_mixing:(m,r)、error_nus を受け取ります。
誤差潜在分散は1で振幅を混合係数に持たせます。

| 予測API | 意味・非バッチ形状 |
| --- | --- |
| posterior（既定） | 潜在信号 (q,m) |
| posterior（observation_noise=True） | 信号＋Colored Noise＋白色誤差 (q,m) |
| posterior（observation_noise=Tensor） | 信号＋Colored Noise＋指定対角分散、追加相関因子も保持 |
| component_posterior | 信号全チャネル、誤差全チャネルの順で (q,2m) |

同時共分散は点優先です。過去を含む候補はRTS平滑化、未来候補は最終
フィルタ状態から射影します。固定白色ノイズでは明示的な将来分散が必要です。
条件付き更新・fantasize・状態キャッシュは未対応です。

### 10.4 ロバストFilter

[robust_kalman_filter](../../src/robotorchan/temporal/robust_filter.py)は
既存多変量FilterのInnovation再重み付け機能を利用します。
df は2より大きな有限値、weights:(n,) は各時刻の共通重みです。
全欠損時刻は1であり、kalman は既存KalmanResultです。
RTSへ接続できる状態モーメントを持ちますが、それは固定された作業共分散の
近似推論です。log_likelihood はGaussian作業スコアであり、厳密なStudent-t
尤度として学習やモデル比較に用いません。外れ値判定器ではなく推論部品です。

### 10.5 繰り返し測定・未来ノイズ

[temporal_replicates](../../src/robotorchan/temporal/replicates.py)は
時刻を含む完全な設計行が一致する測定だけを集約します。
TemporalReplicateData の X、Y、Yvar、replicate_variance、counts、inverse は
順に集約入力、平均、平均分散、個別分散、チャネル別回数、元行対応です。
単独測定には singleton_variance が必要です。観測なしのチャネルは
NaNを保持するため、通常のGPへ渡す前に観測済み行を選択します。
状態空間モデルへ渡す固定分散は欠損セルにも正の有限なダミー値が必要です
（観測更新では使用されません）。

[replicate_log_variance_data](../../src/robotorchan/temporal/noise_prediction.py)は
出力ごとに測定回数2以上かつ正の標本分散を選択し、補正対数分散と
Trigamma分散を返します。通常の固定ノイズSingleTaskGPが学習を担当し、
predicted_replicate_variance はその潜在対数分散Posteriorを個別測定分散または
独立平均分散に変換します。繰り返し回数で平均分散を割る仮定は、
共通のColored Noiseを含む測定では成立しません。
未来のノイズ予測と応答GPは独立した推論部品です。

### 10.6 入力誤差とScenario Moment View

[既存入力不確実性モデル](../../src/robotorchan/models/uncertain/uncertain_input.py)
は訓練入力のGaussian分布を期待RBF共分散で扱います。
[scenario_predictive_moments](../../src/robotorchan/temporal/uncertain_prediction.py)
は予測時にシナリオ (s,...,q,d) と重み (s,) を受け取ります。
多出力では covariance_layout に point_major または output_major を明示します。
返る共分散は常に点優先で、シナリオ内の共分散とシナリオ間平均変動を含みます。

[ScenarioMomentGP](../../src/robotorchan/models/temporal/scenario.py)は
学習済みモデルを保持するBoTorch Modelビューです。offsets:(s,d) は
各候補に共通の入力変動、(s,q,d) は候補別の変動です。
後者は候補バッチの q と一致させる必要があります。
Gaussianモーメント近似を返し、既存の獲得関数に接続します。
カテゴリへの加算誤差や実行可能範囲外のシナリオを自動修正しません。
潜在Posterior専用で、学習は元モデルの担当です。

### 10.7 打ち切り観測

[CensoredSingleTaskGP](../../src/robotorchan/models/temporal/censored.py)は
lower・upper:(n,1) と既知の noise_scale を受け取ります。
等しい有限境界は通常観測、負・正の無限境界は左・右打ち切り、
異なる有限境界は区間観測です。全実数を表す区間とNaNは受け付けません。
censored_gaussian_log_prob は対数密度または安定化した対数区間確率を返します。
GaussHermiteQuadrature1Dで変分ELBOの期待尤度を計算し、
既存変分GPのKL項を再利用します。raw_train_Y は初期化用の有限代理値であって
正確な観測値ではありません。尤度はlower・upperから計算します。

Mixed入力は cat_dims と cont_kernel_factory、Long形式多出力は
完全なLMCカーネルと[多出力ビュー](../../src/robotorchan/models/temporal/lmc.py)
を利用します。観測ノイズを含むGaussian Posteriorは提供せず、
潜在Posteriorに限定します。切断、未知測定尺度の推定、打ち切り観測値の
混合分布予測は現在の対象外です。

### 10.8 BO・AL・検証

モデルの通常Gaussian潜在PosteriorはLogEI、qPosteriorVariance、qLogEHVIに
接続できます。打ち切りの代理値を改善量の真の基準に使わず、通常観測から
基準を作るか、潜在推定に基づく選択規則を明示します。
Mixed・q>1は既存Optimizerの逐次割当てを利用します。
Scenario Moment Viewは非線形効用をシナリオ積分した厳密な獲得関数ではありません。

数値検証は[相関観測ノイズ](../../tests/temporal/test_observation_noise.py)、
[Colored Noiseモデル](../../tests/temporal/test_colored_noise_model.py)、
[ロバスト時系列カーネル](../../tests/temporal/test_robust_temporal_kernels.py)、
[Filterと繰り返し測定](../../tests/temporal/test_robust_filter_replicates.py)、
[未来ノイズ・入力誤差・打ち切り](../../tests/temporal/test_noise_prediction_censoring.py)、
[多出力・Mixed](../../tests/temporal/test_phase9_multioutput.py)を参照してください。
一連の学習・予測・可視化・候補提案は
[Notebook 76](../../examples/notebooks/76_robust_temporal_gp.ipynb)で扱います。


## 11. 大規模時系列GPの選択と利用

全観測を使うExact GPを基準として、計算予算と必要な予測精度からモデルを選択します。

| 条件 | 候補 | 注意点 |
| --- | --- | --- |
| 多数の不規則観測、外部説明変数 | Temporal SVGP | 誘導点数と学習収束を確認 |
| 一次元時刻・定常カーネル | Temporal SKI | 予測範囲を格子に含める |
| 直近の観測が重要 | Temporal Local GP | 遠い過去の情報を失う |
| 半整数Matérn・時刻のみ | StateSpaceMaternGP | 過去の平滑化と未来予測を区別 |
| 全時刻で全タスク観測 | KroneckerMultiTaskGP | 分離可能な共分散を仮定 |

### 11.1 モデル構築・学習

```python
from robotorchan.models.temporal import (
    StateSpaceMaternGP,
    make_temporal_local_gp,
    make_temporal_ski_gp,
    make_temporal_svgp,
)

svgp = make_temporal_svgp(train_X, train_Y, num_inducing=16)
svgp.fit(epochs=60, batch_size=32)
ski = make_temporal_ski_gp(
    train_X, train_Y, grid_size=64, grid_bounds=(-0.1, 1.2)
)
ski.fit()
local = make_temporal_local_gp(
    train_X, train_Y, center=0.8, cutoff=0.8, size=32
)
local.fit()
state = StateSpaceMaternGP(train_X, train_Y, nu=1.5)
state.fit()
```

例では時刻を0〜1程度に正規化し、未来予測範囲を1.2までとします。
実際のデータに合わせて格子範囲・cutoffを指定してください。
SVGPは全入力列を利用できますがSKIは指定した時刻列のみを利用します。
Local GPの部分集合は学習前に固定し、候補最適化の途中では変更しません。
cutoffは観測時刻に対する条件であり、ラベルの到着遅延は別途管理します。

### 11.2 状態再利用と候補提案

```python
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.optim import optimize_acqf

state.eval()
state.requires_grad_(False)
state.prepare_future_prediction()
posterior = state.posterior(query_X)
acqf = qUpperConfidenceBound(state, beta=0.2)
candidates, value = optimize_acqf(
    acqf, bounds, q=2, num_restarts=5, raw_samples=64
)
state.clear_future_prediction()
```

boundsの時刻範囲は実際に選択可能な未来時刻とします。
時刻が意思決定変数ではない問題では、時刻を固定して操作変数だけを探索します。
状態空間モデルは時刻のみを入力とするため、後者では外部変数を扱えるSVGP等を使います。
パラメータの凍結は候補入力に対する勾配を停止しません。
再学習前にはstate.requires_grad_(True)を実行します。
状態再利用は未来のみの推論用であり、過去を含む予測は平滑化経路を使います。

### 11.3 Mixed・多出力

```python
from robotorchan.models.temporal import make_temporal_multioutput_svgp

mixed = make_temporal_svgp(
    train_X, train_Y, num_inducing=16,
    cat_dims=[1], learn_inducing_points=False,
)
mixed.fit(epochs=60, batch_size=32)
multi = make_temporal_multioutput_svgp(
    train_X, train_Y_multi, num_inducing=16
)
for member in multi.models:
    member.fit(epochs=60, batch_size=32)
```

Mixedではカテゴリ列を含む観測行を誘導点として固定します。
BoTorchのoptimize_acqf_mixedにカテゴリごとのfixed_features_listを渡します。
q>1の標準Mixed探索は逐次方式です。
独立多出力SVGPはModelListを返し、出力間相関は仮定しません。
多目的BOにはqLogExpectedHypervolumeImprovementを利用できます。
相関を学習する完全ブロック設計では既存KroneckerMultiTaskGPを検討します。

### 11.4 性能・精度の比較

```python
from robotorchan.temporal.scalable_benchmark import (
    benchmark_temporal_gp,
    benchmark_temporal_gp_isolated,
    benchmark_temporal_sensitivity,
    benchmark_ski_approximation,
    benchmark_structured_matmul,
    benchmark_block_temporal_gp,
)

rows = benchmark_temporal_gp(n_train=64, n_test=24)
memory = benchmark_temporal_gp_isolated(n_train=64, n_test=24)
sensitivity = benchmark_temporal_sensitivity(n_train=64)
ski_error = benchmark_ski_approximation()
matvec = benchmark_structured_matmul()
block = benchmark_block_temporal_gp()
```

RMSE、周辺NLPD、95%予測区間被覆率、学習時間、初回・再利用時の予測時間を
比較します。Exact GPと同時に実行した場合は潜在事後平均・共分散との差も返します。
固定パラメータSKI診断は密行列を使う精度比較であり、高速化の計測ではありません。
RSSは独立プロセス全体のピークであり、モデル固有のテンソルメモリではありません。
Windowsではpeak working set、Linux/macOSではru_maxrssを利用します。
構造化行列の要素数は理論値であり、実測RSSと区別します。
Kroneckerモデル比較は独立出力モデルと統計的仮定も異なります。
同じ反復回数は等しい計算予算ではありません。
実データでは複数の時系列分割、乱数seed、計算予算で比較してください。

[Theory](../theory/02_gaussian_process.md) と
[Notebook 77](../../examples/notebooks/77_scalable_temporal_gp.ipynb) に
数理と実行例を示します。

## 12. 実装の担当範囲と次の参照先

| 区分 | 本章での担当範囲 |
| --- | --- |
| Delegated | BoTorch・GPyTorchによる確率モデル、変換、MLL計算、最適化、条件付け |
| Extended | `SingleTaskGP`への元データ保持と学習機能の追加 |
| Implemented | raw buffer管理、MLLオブジェクトの構成、fitへの接続と対応検査 |
| Approximated | 上流の設定に応じた線形代数・予測分散の数値計算 |

数式との接点は、事前分布を作る`forward()`、観測分布の密度を計算するMLL、
訓練側の線形方程式を解くprediction strategyの三か所です。
これらを区別すると、モデルを包むrobotorchanの拡張と、上流が担うGP推論を追えます。

共分散部品の詳細は[KernelのGuide][kernel]、
予測分布を意思決定へ接続する構造は[BOのGuide][bo]へ進んでください。
構築・学習・予測と可視化の使用例は[SingleTaskGP Notebook][notebook]、
数値照合は[条件付き分布の参照テスト][reference-test]、
学習入口とデータ保持の境界条件は[学習契約][fit-test]・[データ来歴][raw-test]を参照できます。

上流コードへのリンクは、BoTorch 0.18.1・GPyTorch 1.15.2・
linear_operator 0.6.1の実装を指します。
ディレクトリへのリンクでは、本文中のファイル名とメソッド名を手掛かりに読めます。

[wrapper]: ../../src/robotorchan/models/standard/single_task.py
[base]: ../../src/robotorchan/models/base.py
[b-gp]: https://github.com/pytorch/botorch/blob/v0.18.1/botorch/models/gp_regression.py
[b-gpt]: https://github.com/pytorch/botorch/blob/v0.18.1/botorch/models/gpytorch.py
[b-utils]: https://github.com/pytorch/botorch/tree/v0.18.1/botorch/models/utils
[b-transforms]: https://github.com/pytorch/botorch/tree/v0.18.1/botorch/models/transforms
[b-fit]: https://github.com/pytorch/botorch/blob/v0.18.1/botorch/fit.py
[g-models]: https://github.com/cornellius-gp/gpytorch/tree/v1.15.2/gpytorch/models
[g-mll]: https://github.com/cornellius-gp/gpytorch/tree/v1.15.2/gpytorch/mlls
[g-dist]: https://github.com/cornellius-gp/gpytorch/tree/v1.15.2/gpytorch/distributions
[lin-op]: https://github.com/cornellius-gp/linear_operator/tree/v0.6.1/linear_operator/operators
[kernel]: 03_kernel.md
[bo]: 01_bayesian_optimization.md
[notebook]: ../../examples/notebooks/01_single_task_gp.ipynb
[reference-test]: ../../tests/models/standard/test_phase7_exact_gp_reference.py
[fit-test]: ../../tests/models/contracts/test_exact_gp_fit.py
[raw-test]: ../../tests/models/contracts/test_raw_data_provenance.py
