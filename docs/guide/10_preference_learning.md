# Preference Learning：比較尤度からLaplace近似への実装経路

## この章の対象

[選好学習のTheory](../theory/10_preference_learning.md)で説明した比較確率、
潜在utilityのMAP推定、Laplace近似が、どの処理で計算されるかを追います。robotorchanの`PairwiseGP`はデータ保持と学習入口を拡張し、
比較尤度・推論・条件付けはBoTorchへ委譲します。上流の内部処理はBoTorch 0.18.1のソースに基づきます。

## Theoryの構成要素と処理の対応

Theoryの潜在utilityを $u$、訓練点の共分散を $K$ とします。比較尤度の負の対数Hessianを $C$ とすると、
Laplace近似の共分散は $(K^{-1}+C)^{-1}$ です。式の導出はTheoryの10.6・10.7・10.11・10.13・10.14節を参照してください。

| 理論上の構成要素 | 実装するクラス・メソッド | 計算の担当 |
| --- | --- | --- |
| 勝者と敗者のutility差 | `PairwiseGP.set_train_data()`の比較行列`D` | BoTorch |
| probit比較確率 | `PairwiseProbitLikelihood._calc_z()`・`p()` | BoTorch |
| 負の対数尤度の勾配・Hessian | `negative_log_gradient_sum()`・`negative_log_hessian_sum()` | BoTorch |
| utilityのMAP推定 | `PairwiseGP._update()`・`_grad_posterior_f()` | BoTorch・SciPy |
| Laplace近似共分散 | `PairwiseGP.forward()`の学習モード | BoTorch・PyTorch |
| 近似対数周辺尤度 | `PairwiseLaplaceMarginalLogLikelihood.forward()` | BoTorch |
| 新しい点での予測 | `PairwiseGP.forward()`の評価モード・`posterior()` | BoTorch |
| 元の比較データの保持 | `RawDataMixin._store_raw_tensor()` | robotorchan |
| 学習目的の構成と最適化への接続 | wrapperの`make_mll()`・`fit()` | robotorchanからBoTorchへ委譲 |

表の`PairwiseGP`の内部メソッドは、特記したwrapper部分を除きBoTorchの実装です。robotorchan側に別のLaplaceソルバはありません。

## 継承とデータの来歴

[wrapper][wrapper]の継承は
`PairwiseGP(RawDataMixin, ModelTrainingMixin, BoTorchPairwiseGP)`です。`BoTorchPairwiseGP`はimport時の別名で、
上流クラスは`Model`・`GP`・`FantasizeMixin`を継承します。Gaussian回帰の`ExactGP`を継承する構造とは異なります。

wrapperのコンストラクタは、親を初期化する前に`datapoints`と`comparisons`を`detach().clone()`します。親の初期化後に、
[RawDataMixin][base]がコピーを非永続bufferとして登録します。`raw_datapoints`・`raw_comparisons`は入力の来歴であり、
`raw_train_Y`へ比較indexを詰め替える設計ではありません。

上流の`_consolidate_duplicates()`は近接・重複点を統合し、比較indexを再対応付けます。
このためrawデータと推論用の`datapoints`・`comparisons`はshapeが異なる場合があります。
`train_inputs`・`train_targets`は上流の学習関数へ接続するための状態であり、wrapperが保存したsnapshotとは別です。

## 比較indexを尤度の計算へ変換する

BoTorchの`set_train_data()`は、比較の各行について勝者の列を+1、敗者の列を−1とする行列`D`を構成します。
これにより`D @ utility`が全比較のutility差をまとめて表します。

既定の[PairwiseProbitLikelihood][likelihood]の`_calc_z()`は、その差を $\sqrt{2}$ で割ります。
Theory 10.7節の独立な比較ノイズの差に対応し、上流実装ではノイズ尺度を1に固定しています。`p()`は標準正規CDFを適用します。
Bradley–Terry型のlogistic linkとは別の尤度です。

数値上は`z`を`[-3,3]`へclampし、極端な比較確率での不安定さを抑えます。勾配とHessianは正規密度・CDFに由来するhazard量と`D`から集計します。
これは理想的なprobit式に対する安定化処理であり、clampの存在も数式との対応に含まれます。

既定カーネルはARD RBFを包む`ScaleKernel`で、平均は固定された`ConstantMean`です。比較ノイズ尺度とutility尺度を別々に同定する代わりに、
kernel output scaleで尺度を扱います。`posterior()`の`observation_noise`は上流で無視され、回帰GPと同じノイズ加算にはなりません。

## MAP utilityを解く内部更新

`_update()`は、現在のカーネルで`_update_covar()`を呼んだ後、負の対数事後密度の停留条件をSciPyの`optimize.fsolve()`で解きます。
`_grad_posterior_f()`は比較尤度の勾配に、Cholesky solveで計算する $K^{-1}(u-m)$ を加えます。
`_hess_posterior_f()`はpriorとlikelihoodのHessianを組み合わせます。

初期値には前回解を再利用し、未設定なら勝数に基づく値へ小さな摂動を加えます。SciPy側の解法はCPUで動き、batchは個別に処理されます。
`xtol`・`maxfev`はこの内部解法の停止条件であり、カーネルの学習回数ではありません。

得られたMAP点から`_util_newton_updates()`でPyTorch上のNewton更新を行い、カーネルパラメータへ勾配がつながるutilityを構成します。
比較データに対するMAP推定と、ハイパーパラメータの最適化を分離しつつ接続するためです。`PairwiseGP`ではコンストラクタの親初期化中にもこの内部更新が起こり得ます。
単にオブジェクトを構築するだけの軽いGaussian回帰wrapperとは処理が異なります。

## Laplace共分散と近似周辺尤度

学習モードの`forward()`はMAP点を平均として、共分散を$K-K(I+CK)^{-1}CK$ の形で構成します。
これはTheory 10.14節の $(K^{-1}+C)^{-1}$ の変形です。実装は`torch.linalg.solve()`を使い、Hessianを含む逆行列を式どおりに二重に反転しません。

wrapperの`make_mll()`が作るのは、
[PairwiseLaplaceMarginalLogLikelihood][pairwise]です。
その`forward()`はMAP点での比較log likelihood、priorの二次形式、`I + K @ likelihood_hess`のlog determinantを組み合わせ、
負の対数事後項には0以上へのclampを適用し、登録されたパラメータpriorの対数確率も加えます。したがってGaussian観測を厳密積分した`ExactMarginalLogLikelihood`
とは別の学習目的です。

wrapperの`fit()`は、この目的を`fit_gpytorch_mll()`へ渡します。最適化器の選択は上流のfittingに委譲し、wrapperに独自のパラメータ更新則はありません。

既定のL-BFGS-Bでは、1反復あたりの直線探索上限 `maxls` を100に設定します。反復数の上限 `maxiter` は別に指定できます。

```python
model.fit(optimizer_kwargs={"options": {"maxiter": 20, "maxls": 100}})
```

`maxls` を明示した場合はその値を使い、他のSciPyソルバーにはこの設定を追加しません。`ABNORMAL` を伴う学習失敗では直線探索が原因の一つになり得ます。上限を広げた場合にも失敗するデータでは、入力スケール、比較の重複、学習条件を確認します。

## 予測と近似上の制限

評価モードの`forward()`は、訓練側のMAP utilityとHessianを再利用します。予測平均は、
Cholesky solveで得る $K^{-1}(\hat u-m)$ へ交差共分散を掛け、予測点のprior meanを加えます。
共分散補正は`hlcov_eye = C @ K + I`をキャッシュし、`solve(hlcov_eye, C @ K_X*)`を使って構成します。比較グラフ由来の`C`自体が特異でも、
その逆を直接必要としない表現です。

`posterior()`はこの分布を`GPyTorchPosterior`に包みます。返るGaussianは非Gaussianな比較posteriorのLaplace近似であり、
潜在utilityを厳密にGaussianとして条件付けた結果ではありません。共分散のCholesky処理にはjitterによる安定化も入ります。

単一utilityの表現では、評価者間の差や循環選好を独立した構造としてモデル化しません。EUBOなどの次の比較対象の選択、BOPEのoutcomeモデルと選好モデルの分離は、
このwrapperの推論とは別の層です。獲得関数側の接続は[Lookaheadの実装](acquisition/06_lookahead.md)も参照してください。

## EUBOによる逐次選好最適化の実装経路

比較結果から次の候補を選ぶ処理は、モデル本体ではなく獲得関数と最適化器が担当します。

| 処理 | 公開API | 担当 |
| --- | --- | --- |
| 比較データから潜在効用を推定 | `robotorchan.models.PairwiseGP` | robotorchan wrapper / BoTorch |
| モデルを再学習 | `PairwiseGP.fit()` | robotorchanからBoTorchへ委譲 |
| 次の2候補の期待効用を評価 | `AnalyticExpectedUtilityOfBestOption(pref_model=model)` | BoTorch |
| 2候補を探索 | `optimize_acqf(q=2)` | BoTorch |
| 比較結果を蓄積 | `torch.cat` と winner/loser index | 利用側のワークフロー |

`AnalyticExpectedUtilityOfBestOption`は`PairwiseGP`のposteriorを用います。
`q=2`では2点を同時に提案します。`previous_winner`を指定する既存Notebookの
`q=1`例は、既知候補と新規候補を比較する別の利用形態です。

比較の各行は常に`[winner, loser]`で、両者は`datapoints`の行番号を参照します。
新しい2点を末尾に追加するときは、追加前の点数をoffsetとして比較indexを作成します。
新しい比較を反映する際は、蓄積済みの`datapoints`と`comparisons`から
`PairwiseGP`を再構築し、`fit()`します。上流の内部状態を直接書き換えません。

対応する統合テストは
[EUBO統合テスト](../../tests/acquisition/test_preference_eubo.py)と
[逐次ループテスト](../../tests/acquisition/test_preference_sequential_loop.py)です。
EUBOとランダム比較の評価は
[EUBOベンチマーク](../../examples/preference_eubo_benchmark.py)で行います。
これは合成効用を使う例であり、EUBOが常に優れるという保証ではありません。

## 関連資料

実行手順は[Preference Notebook][notebook]、引数と利用方法は[モデルのAPI資料](../models/preference_learning.md)、
境界条件の確認は[Pairwiseテスト][tests]を参照してください。理論の参考文献は対応するTheory章にまとめています。

[wrapper]: ../../src/robotorchan/models/preference/pairwise.py
[base]: ../../src/robotorchan/models/base.py
[pairwise]: https://github.com/pytorch/botorch/blob/v0.18.1/botorch/models/pairwise_gp.py
[likelihood]: https://github.com/pytorch/botorch/blob/v0.18.1/botorch/models/likelihoods/pairwise.py
[notebook]: ../../examples/notebooks/24_pairwise_gp.ipynb
[tests]: ../../tests/models/preference/test_pairwise_gp.py


## Mixed Preference BO：理論と実装の接続

`MixedPairwiseGP` は、連続変数とカテゴリ変数を含む入力に対して、
`make_mixed_covar_module` で構成した共分散を `ScaleKernel` で包み、
BoTorchの `PairwiseGP` に渡します。比較尤度とLaplace近似は引き続きBoTorchが担当します。

2候補の選好を尋ねる場合、`AnalyticExpectedUtilityOfBestOption` (EUBO) は
`q=2` のペアを評価します。`optimize_mixed_preference_pair` は2候補それぞれの
カテゴリ割当てを列挙し、残る連続次元をBoTorchの `optimize_acqf(q=2)` で
同時最適化します。BoTorchの通常の逐次Mixed最適化で `q=1` に分割することはしません。

`run_mixed_preference_loop` は1ラウンドに1ペア、
`run_mixed_preference_batch_loop` は1ラウンドに複数の独立したペアを提案します。
後者も同一の事後分布から個別の `q=2` EUBOを評価する方式であり、
`q>2` のjoint acquisitionやlistwise比較尤度ではありません。
フィードバックは各ペアの勝者index（0または1）で、
比較履歴には各ペアの `[winner, loser]` の行を追加します。

重複回避は同一ラウンドで選ばれたペア同士を対象とし、順序を入れ替えた
同一ペアも検出します。`min_pair_distance` はboundsで正規化した連続次元の
差とカテゴリの一致・不一致を使うヒューリスティックです。
重複時はランダムな代替候補をEUBOで選びますが、厳密な最適性や
過去の全観測点との重複回避は保証しません。

実行例は [Mixed Preference BO Notebook](../../examples/notebooks/25_mixed_preference_bo.ipynb)
を参照してください。
