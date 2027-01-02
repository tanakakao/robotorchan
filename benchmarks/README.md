# Benchmark scripts

このディレクトリには robotorchan の比較・回帰確認に使う実行スクリプトを置きます。

高次元 Bayesian optimization の実験条件と結果の解釈契約は [docs/benchmarks/high_dimensional](../docs/benchmarks/high_dimensional/README.md) を参照してください。

`src/robotorchan/benchmarks/` はライブラリから再利用する構造的 benchmark API、
このルート `benchmarks/` は手動・実験用の executable script という責務で分離します。

ルート `benchmarks/` は importable package ではありません。再利用する定義・metric・scenario は
`robotorchan.benchmarks` に置き、このディレクトリのファイルは script path から実行します。

主なスクリプト:

- `high_dimensional/high_dimensional_sequential_bo.py`: q=1 sequential BO
- `high_dimensional/high_dimensional_batch_bo.py`: joint q-batch BO
- `high_dimensional/high_dimensional_bo.py`: 高次元モデル比較
- `high_dimensional/high_dimensional_inputs.py`: 入力次元に対する predictive benchmark
- `high_dimensional/high_dimensional_multitask.py`: multi-task 高次元 benchmark
- `high_dimensional/high_dimensional_saas.py`: SAAS 系 benchmark
- `high_dimensional/high_dimensional_acqf_optimization.py`: acquisition optimization benchmark
- `surrogates/expressive_predictive.py`: expressive surrogate predictive benchmark
- `surrogates/non_gp_surrogates.py`: empirical non-GP surrogate predictive diagnostics
- `active_learning/q_epig_batch_comparison.py`: marginal / joint / pending-aware qEPIG の同一予算比較\n- `advanced_bo/trust_region/turbo.py`: Ackley / Rosenbrock / Levy で Global BO と TuRBO を比較する再現可能 benchmark

実装の正は各スクリプトと `tests/benchmarks/` です。文書側には、再現に必要な条件と比較結果を誤解しないための境界を残します。

## qEPIG batch comparison

```bash
uv run python benchmarks/active_learning/q_epig_batch_comparison.py --seed 0 --q 2
```

各手法について獲得関数値、同一の joint EPIG / pending 条件付き EPIG、候補間最小距離、
最適化時間を JSON Lines 形式で出力します。獲得関数値そのものは目的関数が異なるため、
手法間で直接比較しないでください。候補間距離は多様性の診断値であり、最適化性能の証明ではありません。
単一 seed の例は動作確認用です。統計的な優劣の主張には複数 seed と反復評価が必要です。


## Known-DAG Causal BO benchmark

Run `python benchmarks/advanced_bo/causal/causal_bo.py --seeds 0,1,2 --iterations 5`
to compare CBO, fixed-full-intervention GP-BO and Random Search from
identical initial hard-intervention experiments. Per-evaluation CSV
and seed-aggregated JSON outputs include best outcome, simple regret,
and cumulative intervention cost. Interpretation and limitations are
in [docs/benchmarks/README.md](../docs/benchmarks/README.md).


## Decoupled Bayesian optimization

同一の初期観測と累積評価予算で、全出力を測定する Coupled BO と部分観測を選択する
Decoupled BO を比較します。各スクリプトは JSON Lines を標準出力に書き出します。

| スクリプト | 対象 |
| --- | --- |
| `decoupled_bo.py` | Branin-Currin、ZDT1、DTLZ2、EPIG/KG/HVKG/Random/Sobol |
| `decoupled_constrained_bo.py` | 制約付き回帰、Mixed Process Yield |
| `decoupled_multifidelity_bo.py` | 離散 fidelity と部分観測 |
| `decoupled_heterogeneous_bo.py` | 回帰と二値・多クラス・順序分類 |
| `decoupled_materials_bo.py` | 強度・導電率・品質合否の材料探索模擬問題 |
| `decoupled_report.py` | コスト整列、Bootstrap、比較グラフ |

学習を含む最小実行例（初期コスト16、総予算20）:

```bash
uv run python benchmarks/advanced_bo/decoupled/decoupled_bo.py --problem branin_currin --seeds 0,1 --budget 20 --policies kg > decoupled.jsonl
uv run --extra examples python benchmarks/advanced_bo/decoupled/decoupled_report.py decoupled.jsonl --metric hypervolume --start 16 --stop 20 --plot decoupled.png
```

材料探索の例:

```bash
uv run python benchmarks/advanced_bo/decoupled/decoupled_materials_bo.py --seeds 0,1,2 --weights 0.5 --budget 60 > materials.jsonl
uv run --extra examples python benchmarks/advanced_bo/decoupled/decoupled_report.py materials.jsonl --metric utility --start 36 --stop 60 --baseline coupled_particle_kg --plot materials.png
```

- 初期観測も予算に含めます。残予算で評価できない場合は終了します。
- 共通コスト格子では直前の推奨結果を保持し、未来の観測値を補間しません。
  終了後の保持は追加観測がない場合の性能を表します。中断した実験とは区別してください。
- Bootstrap は seed 軌跡単位で再標本化する点ごとの区間です。同時信頼帯ではありません。
  少数 seed は動作確認用です。比較には十分な独立 seed と同一条件が必要です。
- 欠損した regret をゼロに置換しません。制約付き問題では feasibility を別に報告します。
- KG と材料探索の効用は固定重みのスカラー化です。HVKG の Pareto 最適化とは区別します。
- 模擬真値は評価指標の算出にも使用しますが、学習には選択された出力のみを追加します。
- Multi-Fidelity のコスト、分類の効用、Particle KG の粒子数は実験設定であり、
  実測材料データに対する性能保証ではありません。

実行可能な比較・可視化の例は [Notebook 69](notebooks/decoupled_bo.ipynb) を参照してください。

HVKGの現在価値は有限候補集合上の最大2点のHypervolumeとし、fantasy側の推奨集合サイズに揃えます。現在価値の有限格子近似とfantasy側の連続最適化には差が残ります。報告用Hypervolumeは従来通り有限候補集合上の全非劣推奨点の真値で評価します。

## Cross-library comparison

[Cross-library benchmark](cross_library/README.md) explains the locked
CPU environment, paired initial data, adapters, and JSONL/CSV results.
The [benchmark notebook index](../examples/notebooks/benchmarks/README.md)
covers executable examples by topic.

## オンライン時系列GP

`python benchmarks/temporal/temporal_online.py --seeds 0,1,2` で全再学習・Window・Weighted Exact・Streaming・Elapsed Streaming・Adaptive Streamingを比較します。定常、急変、漸変、不規則時刻の各系列に対して、更新前のRMSE・NLPD・95%被覆率、予測時間・更新時間、保持行数、登録テンソル容量、再学習回数をJSONLで出力します。初期学習時間は除外し、登録テンソル容量はRSSとは区別します。Exact系は既知ノイズ、SVGP系は学習ノイズを使用します。[理論](../docs/theory/temporal_online_gp.md)・[Guide](../docs/guide/temporal_online_gp.md)・[Notebook 78](../examples/notebooks/78_online_temporal_gp.ipynb)を参照してください。

## 時系列予測

`python benchmarks/temporal/temporal_forecast.py --seeds 0,1,2 --horizons 5 --n 60 --initial-size 30` でPersistence・Direct・Recursive Mean・Recursive Pathwise・Jointを比較します。定常・非定常・不規則系列の共通起点で再学習し、ホライズン別RMSE・MAE・Gaussian NLPD・CRPS・被覆率・区間幅とEnergy ScoreをJSONL出力します。PersistenceのNLPDと平均代入のEnergy Scoreは比較対象外です。[Notebook 79](../examples/notebooks/79_temporal_forecasting.ipynb)に可視化・長期予測時間の計測例があります。

## 時系列分類

`python benchmarks/temporal/temporal_classification.py --seeds 0,1,2` で6予測方式を共通起点で比較します。`python benchmarks/temporal/temporal_classification_adaptation.py --seeds 0,1,2` で固定モデル・全履歴再学習・Window・Adaptiveと、同一予測の校正前後を比較します。二値・多クラス・順序、定常・非定常・不規則・遅延の系列を使用し、JSONLで指標と再学習回数を出力します。予測比較と適応比較の起点は同一ではないため、別の実験として解釈してください。[Theory](../docs/theory/temporal_classification.md)・[Guide](../docs/guide/temporal_classification.md)・[Notebook 80](../examples/notebooks/80_temporal_classification.ipynb)を参照してください。

## 物理モデルの誤指定と残差学習

`python benchmarks/surrogates/physics_discrepancy.py --seeds 0,1,2 --n 8 --maxiter 30`
で物理モデル単体・通常GP・加法・乗法・アフィン補正を比較します。
近似物理式、係数の偏り、逆方向の傾向を持つ物理式の3条件で、同じ seed の学習点、
観測ノイズ、評価点を共有します。補間は観測点の最小・最大の間、
外挿は 0.71–1.0 です。JSONL の latent_nlpd と coverage95 は潜在真値に対する
点ごとのガウス予測スコア・95%区間被覆率であり、観測ノイズ込みの予測とは異なります。
決定論的基準には確率指標を付与しません。全 GP で同じ既知観測ノイズと RBF 系カーネルを使用し、
乗法モデルでは物理重みによって共分散を変調します。合成問題であり、少数 seed の
結果から一般的優位性を主張しません。[Guide](../docs/guide/physics_discrepancy.md)を参照してください。

CI の physics-discrepancy-benchmark では seed 0,1,2 の全90レコードを検証し、
raw.jsonl、summary.csv、通常 GP との差を seed 単位で集計した paired.csv、
revision.txt と requirements.txt を physics-discrepancy-pilot artifact に保存します。
結果は潜在真値に対する評価であり、観測値の予測区間評価とは区別します。

初回の検証済み集計は
[summary.csv](surrogates/results/physics_discrepancy/summary.csv) と
[manifest.json](surrogates/results/physics_discrepancy/manifest.json) に保存しています。
[CI run 48453440339](https://github.com/tanakakao/robotorchan/actions/runs/48453440339)
のログから150集計行を取得したものです。生の90レコードと paired.csv は Actions artifact にあり、
このコミットには含めていません。外挿 RMSE は通常 GP が全3条件で最小でした。
逆方向の物理式では乗法補正の補間 RMSE が小さい一方、外挿被覆率は35.4%でした。
アフィン補正の近似物理式条件では外挿 NLPD の seed 間ばらつきが大きく、
点推定による過信に注意が必要です。3 seed・単一合成問題の結果です。

## 物理カーネルの対称性とデータ効率

`python benchmarks/surrogates/physics_kernels.py --seeds 0,1,2 --budgets 4,8 --maxiter 30 --output physics-kernel-output`
で通常 RBF GP と反射不変 GP を比較します。真の反射対称性が正しい場合と、
奇関数成分を含む誤指定の場合を分け、正側だけで学習し正側と反射側で評価します。
各条件で観測点・ノイズを共有し、RMSE、MAE、潜在 NLPD、95%被覆率・幅、
正負対応点の予測平均差の RMSE を記録します。4点と8点の予算は独立の比較であり、
同じ seed の予算間の観測集合やノイズの入れ子性は保証しません。
対称性残差は制約充足の指標であり、誤指定条件で小さい値が正確な予測を意味しません。
CI の physics-kernel-benchmark は48レコードを検証し、生データ・集計・paired差分を
ログと artifact に残します。単一合成問題の予備評価であり一般的優位性は主張しません。

検証済みの初回結果を [raw.jsonl](surrogates/results/physics_kernels/raw.jsonl)、
[summary.csv](surrogates/results/physics_kernels/summary.csv)、
[paired.csv](surrogates/results/physics_kernels/paired.csv)、
[manifest.json](surrogates/results/physics_kernels/manifest.json) に保存しました。
[CI run 48505559829](https://github.com/tanakakao/robotorchan/actions/runs/48505559829)
の実行ログから全48生レコード、96集計行、48対応差分行を取得しています。
8点の正しい対称性では反射側RMSEが0.6301から0.0443へ低下しました。
誤った対称性ではRMSEが1.1612から0.7520へ低下する一方、95%被覆率は40%から2.5%へ
悪化しました。制約充足と予測精度、不確実性の校正は別々に評価する必要があります。

### Physics derivative pilot

Run `python benchmarks/surrogates/physics_derivatives.py --output physics-derivative-output`.
The default design uses three seeds, 4 and 8 base value observations, three
sensitivity-noise/bias scenarios, seven methods, and two evaluation regions
(252 records). All methods share the initial values. The first- and second-
derivative methods use 2n and 3n scalar observations; value-only controls at
the same row counts use additional independently sampled locations. This is
a row-count comparison, not an equal-cost comparison. All nonphysics methods
use zero mean; the physical mean is the known trend x. Exact models receive
known random-noise variances, but not the additive systematic derivative
bias. The variational comparison uses fixed value inducing points and a
learned common Gaussian noise, so it is not an isolated approximation
comparison. Fit time includes construction and training, excludes prediction,
and depends on runner hardware. Latent RMSE, MAE, NLPD, 95% coverage and
interval width use noise-free truth, not future noisy measurements.
The CI artifact retains raw records, summaries, paired differences, revision
and installed dependencies. This is a small synthetic pilot, not evidence
of universal superiority or production-scale speedup.

### Physics operator pilot

Run `python benchmarks/surrogates/physics_operators.py --output physics-operator-output`.
Three seeds, two base value budgets (4, 8), three scenarios and five methods
produce 90 records. All methods use the same operator kernel and initial
noisy value observations. Controls use n or 2n value rows; equation methods
add n finite curvature observations with noise standard deviation 0.15.
Shape methods apply n soft derivative sign observations by ADF (slack
standard deviation 1.0) after Gaussian training. Correct physics, biased
curvature and a genuinely nonmonotone truth are separate conditions.
The latter retains the correct curvature but supplies a false monotone prior.
Report latent RMSE, NLPD, 95% coverage and width, true-equation residual RMSE
and fraction of grid locations with negative posterior mean derivative.
That fraction is not posterior joint feasibility or a violation of the true
physics in the nonmonotone scenario. Fit time excludes ADF and prediction.
Additional physical information is not equivalent to additional experimental
cost. The pilot is a one-dimensional synthetic problem, not a general PDE
benchmark. CI saves raw, summary, paired comparisons, revision and environment.

For the operator pilot, dense posterior covariance is checked and repaired
only within an explicit spectral tolerance of 1e-8 times the maximum prior
marginal variance (scale floor 1). Negative eigenvalues within that budget
are clipped to zero; larger defects raise. All methods use the same rule.
Raw records include psd_atol and psd_correction; summaries include the
spectral norm of the correction. This is a numerical safeguard, not an
additional observation-noise term or relaxation of an exact constraint.

The verified first result is archived in
[summary.csv](surrogates/results/physics_operators/summary.csv) and
[manifest.json](surrogates/results/physics_operators/manifest.json).
[CI run 48914898656](https://github.com/tanakakao/robotorchan/actions/runs/48914898656)
validated 90 raw records and 240 summary rows. Raw and paired records remain
in the original artifact, not in this commit. With eight base observations
and correct physics, equation-plus-shape RMSE was 0.018724 versus 0.070917
for the 16-value control; coverage was 100% versus 75.6%.
Wrong curvature reduced equation-plus-shape coverage to 20.3%, despite zero
negative mean-derivative rate. This illustrates the need to evaluate
misspecified physics and calibration separately from constraint satisfaction.


### Bayesian calibration pilot

Run `python benchmarks/surrogates/physics_calibration.py --output physics-calibration-output`.
Three seeds, two observation budgets (8, 16), two truth scenarios (with and
without GP discrepancy), two assumed covariance models and four inference
methods produce 96 paired records. All methods share observations and test
truth within each seed and budget. Budgets are not nested. The Gaussian
linear model has a known analytic posterior for each assumed covariance;
the covariance hyperparameters and measurement variance are fixed, not inferred.
MCMC uses analytic curvature whitening, so runtime and mixing do not represent
a general nonlinear inverse problem. VI uses the default diagonal Gaussian
in original coordinates. MAP reports point errors only.

Metrics include parameter recovery RMSE, error relative to the analytic
posterior mean and covariance, extrapolation latent prediction RMSE,
moment-based Gaussian NLPD, pointwise 95% coverage and width, and inference
time. MCMC reports acceptance and classical split R-hat. Prediction metrics
for MCMC use estimated moments, not the exact empirical mixture density.
The held-out latent truth excludes new measurement noise. The CI job retains
raw JSONL, seed summaries, paired differences against noise-only calibration,
revision and dependency versions. This small synthetic pilot tests numerical
behavior and confounding; it does not establish universal inference rankings.
See [calibration guide](../docs/guide/physics_calibration.md).


The verified run [49000438427](https://github.com/tanakakao/robotorchan/actions/runs/49000438427)
completed all 96 records. The 224 aggregate rows are retained in
[summary.csv](surrogates/results/physics_calibration/summary.csv), with
[provenance](surrogates/results/physics_calibration/manifest.json).
The raw records, paired differences, revision and dependency files remain in
the Actions artifact; they are not included in the repository snapshot.
For the GP-discrepancy truth, 16 observations and Laplace inference, modeling
the discrepancy reduced mean parameter RMSE from 0.3851 to 0.2907 and
extrapolation RMSE from 0.1656 to 0.0818. Pointwise latent 95% coverage changed
from 52.8% to 100%. Laplace covariance error was approximately 1.25e-17
under the correctly specified covariance. Diagonal VI covariance error was
0.0636, versus 0.0123 for the curvature-whitened MCMC. These are three-seed
pilot averages, not evidence of general superiority or calibrated coverage.


### Physics-informed multi-fidelity pilot

Run `python benchmarks/surrogates/physics_multifidelity.py --output physics-multifidelity-output`.
Three seeds, two allocation sizes (3, 6), three scenarios (linear, nonlinear,
wrong physical prior), and six methods yield 108 records. The high-only GP
uses 2n high observations; mixed methods use n high and 4n low observations.
High and low evaluation costs are 4 and 1 respectively, so total cost is 8n
for every method. Mixed methods share data exactly; high-only includes the
same n high observations plus n additional high observations. Budgets need
not be nested. Low data include paired noisy observations at upper training
sites. The nonlinear stage uses these observed low responses as features,
without integrating training-input measurement uncertainty.

Methods are high-only GP, native multi-fidelity GP, physics-mean native GP,
linear autoregressive residual GP with trainable scalar transfer, input-dependent
autoregressive GP with fixed transfer 0.5+x, and independent nonlinear stages
with 64 predictive paths. The physical mean is deliberately misspecified in
the wrong-physics scenario; other methods do not receive that mean.
The prior is supplied at no extra evaluation cost, so the budget comparison
does not account for prior acquisition or simulator development.

Report latent RMSE, pointwise 95% coverage and width, moment-based Gaussian
NLPD (not exact nonlinear mixture log density), recommendation regret on the
same 41-point target grid, fit and prediction times. Nonlinear intervals use
empirical quantiles; Gaussian intervals use normal quantiles. Regret is the
difference between the best grid truth and truth at the posterior-mean
maximizer, not cumulative BO regret or continuous global regret.
The pilot compares fixed allocations, not adaptive fidelity selection;
closed-loop cost-aware acquisition is tested separately. Fit and prediction
times are runner-dependent and nonlinear prediction uses finite Monte Carlo.
CI validates full record coverage, equal cost and finite metrics; artifacts
and bounded log sections retain raw JSONL, summary CSV, paired differences
against high-only, revision and dependency versions.
See [guide](../docs/guide/physics_multifidelity.md).


The first verified archive contains [108 raw records](surrogates/results/physics_multifidelity/raw.jsonl),
[252 aggregate rows](surrogates/results/physics_multifidelity/summary.csv),
[210 paired differences](surrogates/results/physics_multifidelity/paired.csv)
and [provenance](surrogates/results/physics_multifidelity/manifest.json).
The aggregates and paired sample standard deviations were independently
recomputed from the saved raw rows and agreed within 1e-9.
The archive comes from successful benchmark job 150928168229
([run 49065943036](https://github.com/tanakakao/robotorchan/actions/runs/49065943036)).
Full CI at the subsequent archive revision passed all 27 jobs
([run 49066193172](https://github.com/tanakakao/robotorchan/actions/runs/49066193172)).

At equal cost 48 (n=6), mean latent RMSE is:

| Method | Linear | Nonlinear | Wrong physics |
| --- | ---: | ---: | ---: |
| High-only | 0.10495 | 0.07483 | 0.10495 |
| Native MF | 0.09649 | 0.53914 | 0.09649 |
| Physics MF | 0.12064 | 0.03465 | 0.36128 |
| AR | 0.06265 | 0.51682 | 0.06265 |
| Input-dependent AR | 0.20116 | 0.38899 | 0.20116 |
| Nonlinear AR | 0.23698 | 0.29647 | 0.23698 |

Linear AR reduces RMSE by 40.3% relative to high-only, but its pointwise
95% coverage is 72.4% versus 81.3% and recommendation regret is 0.00732
versus 0.00196. Correct nonlinear physics reduces RMSE by 53.7% relative
to high-only (93.6% relative to native MF), with zero grid recommendation
regret for both physics MF and high-only. Its coverage is 78.9% versus
97.6% for high-only; moment NLPD is -1.223 versus -1.933.
Wrong physics raises RMSE to 3.74 times native MF and recommendation regret
to 0.35829 versus 0.03236. The linear and wrong-physics truth and data are
identical by design; only the physical mean changes, so the unaffected
methods are not independent replications of a third data-generating process.

The nonlinear stage predictor is not superior to the high-only control
under this allocation and limited upper-level sample size. Its input
measurement uncertainty is not integrated at training time. A larger
nested-data study, learned input-dependent transfer, and adaptive allocation
comparisons are useful future work, not established improvements.
No statistically general superiority, calibrated coverage, or full Bayesian
nonlinear hierarchy is claimed from these three-seed results.


## Physics-informed 統合ベンチマーク

[統合インベントリ](physics_integration/manifest.json) は既存の10件の
サロゲート評価アーカイブと、CIで再実行した6件の比較キャンペーンを結び付ける。
計16キャンペーン、1,191レコードである。領域別評価と共通基準の繰り返しを含むため、
独立な実験数や学習回数とは解釈しない。各実験内の対応のある比較のみを行い、
異なる真値・予算・評価指標をプールした順位付けは行わない。

### Phase 11–13 の追加保存結果

[CI run 49760042201](https://github.com/tanakakao/robotorchan/actions/runs/49760042201)
の成功ログから以下を取得した。元の実行条件・依存環境・決定系の個別試行は
同runのartifactを参照する。時刻に依存する実行時間は固定性能ではない。

| 評価 | レコード | 保存結果 |
| --- | ---: | --- |
| データ同化・ドメイン適応 | 72 | [個別](physics_integration/assimilation_raw.jsonl)・[集計](physics_integration/assimilation_summary.csv)・[対応差分](physics_integration/assimilation_paired.csv) |
| Physics BO | 75 | [集計](physics_integration/bo_summary.json) |
| Dynamic Physics BO | 60 | [集計](physics_integration/dynamic_bo_summary.json) |
| Physics MFBO | 20 | [集計](physics_integration/mfbo_summary.json) |
| Physics AL | 60 | [集計](physics_integration/al_summary.json) |
| Decoupled Physics AL | 10 | [集計](physics_integration/decoupled_al_summary.json) |

データ同化では線形系のEKF・UKF・cubatureのRMSEは0.18825で一致する。
弱拘束4D-Varは0.15039だが、同化窓全体を使う解析であり、逐次フィルタと
同一の情報条件ではない。ドメイン適応のprequential RMSEは整合条件で
target-only 0.36187、pooled 0.08032、shared/local 0.22991。
逆方向条件ではそれぞれ0.38614、1.14899、0.54179であり、負の転移を確認する。

静的BOは5 seed・8ラウンド・41候補で比較した。整合条件の累積regretは
通常BO 0.83306、物理平均0.75189、piBO 0.78784、ColaBO 0.80401。
逆方向のColaBOは1.16731へ悪化する。最終simple regretは多くの条件でゼロであり、
この有限候補パイロットの識別力には限界がある。
動的BOは5 seed・8ラウンド・21候補、遅延0と0.3を比較した。
遅延なしの累積regretは通常1.60060、整合物理0.14517、偏り0.22079、
逆方向1.05868。逆方向の最終動的regretは0.40261と通常0.20274より悪い。
MFBOは予算上限10、9点格子、4 fantasiesで、整合条件の推奨regretは
通常MFKG 0.00750、物理MFKG 0.00125。ただし平均消費費用は9.4と10で異なる。

ALは5 seed・6ラウンド・21候補で比較した。線形パラメータ推定のtarget errorは
情報量法0.08154、ランダム0.11239、分散法0.08154。
物理場では情報量法のRMSE0.04207に対しランダム0.04895、分散法0.04661。
制約境界では情報量法のtarget error 0.02857がランダム・分散法の0.01905より大きい。
等費用decoupled ALのRMSEはcoupled 0.06714、decoupled 0.07524であり、
部分測定の一般的な優位性は確認されていない。

### 統合評価の解釈

正しい構造知識は外挿・データ効率・動的意思決定の改善に寄与する場合があるが、
誤指定した知識や不十分な不確実性は負の転移、予測区間の過信、regret増加を招く。
精度、被覆率、制約充足、計算費用、実験費用は別々に評価する。
固定サンプル外部物理モデルの45レコードは
[Phase 14のGuide](../docs/guide/physics_informed_foundation.md)に整理した。
本集約は既存合成パイロットの証拠を保存するものであり、新規の大規模実測材料データ、
実際のCAE、完全ベイズPINNまたは一般的な性能優越を立証するものではない。

## Bayesian experimental design pilot

Run `python benchmarks/active_learning/bayesian_design.py --seeds 0,1,2 --samples 64,256`.
Compare NMC and PCE against exact linear Gaussian information on a common
21-point grid. JSONL reports RMSE in nats, selected design, exact-reference
regret and evaluation time. The two estimators share outer, contrast and
noise draws for each seed and sample count. Timings exclude construction.
This is an analytic-reference pilot, not a nonlinear or real-world performance
comparison. No measured results are claimed until the script is executed.

The extended pilot also includes symmetric Bernoulli observations with exact
binary mutual information and a saturating response with two finite parameter
hypotheses and Gaussian noise. The latter uses independent 4096-point normal
midpoint quadrature as a numerical reference, not an exact analytic value.
Each problem has 12 records (36 total). The CI bed-benchmark job retains JSONL.

The finite decision-design pilot (`python benchmarks/active_learning/bayesian_decision_design.py`) compares goal-oriented, greedy EVSI, two-stage EVSI, robust two-stage EVSI and uniform random first designs on four deterministic states. It enumerates outcomes exactly and reports terminal classification accuracy, expected follow-up cost and net utility under nominal and shifted priors (10 rows). All first-design rules share the nominal-prior continuation policy, so this is a first-design comparison, not a full robust adaptive policy. The robust selector aggregates scenario-specific acquisition improvements; the evaluation deliberately does not reveal the shifted prior to the continuation policy. Ties may yield identical designs. The nominal two-stage values are checked against independent exact enumeration. CI retains both JSONL files. The prior saturation benchmark used unit observation noise in its sampler despite a likelihood standard deviation of 0.1; its results from CI run 50577523105 are invalid and superseded by the corrected sampler.

Verified corrected results: [information JSONL](active_learning/results/bayesian_design/information.jsonl), [decision JSONL](active_learning/results/bayesian_design/decisions.jsonl), [manifest](active_learning/results/bayesian_design/manifest.json), [CI run 50591603452](https://github.com/tanakakao/robotorchan/actions/runs/50591603452). All 46 rows were extracted from the successful job log. For saturation, all methods selected design 1.0; mean RMSE at 256 draws was approximately 0.0334 (NMC) and 0.0323 (PCE) nats. All four nonrandom first-design rules selected the same design, with net utility 0.90 versus 0.75 for uniform random. This does not demonstrate an advantage of two-stage or robust design over greedy EVSI.

The additional discriminating fixture uses five deterministic hypotheses and four binary tests. Exact enumeration verifies both one-step and two-step scores, including optional stopping and a follow-up cost of 0.07. Greedy and adaptive first designs are required to differ. A separate comparison aggregates EVSI across two priors, and evaluates the resulting first design under the same nominal-prior terminal decision rule in both scenarios. This distinguishes robust selection from a full robust policy. Four additional records are expected (14 decision records total); the new run has been verified and the saved results now include all 14 decision records.

Final verified evidence: [CI run 50598781641](https://github.com/tanakakao/robotorchan/actions/runs/50598781641), 50 records. In the discriminating fixture, adaptive selection changes the first design from 0 to 1 and improves net terminal utility from 0.7545 to 0.88. Robust EVSI selects design 2 instead of 0 and raises worst-case fixed-rule accuracy from 2/7 to 3/7, with nominal accuracy decreasing from 0.60 to 0.55. These are exact finite synthetic comparisons, not general performance guarantees.

## 逆問題の事後分布と ABC

リポジトリ直下で Matplotlib 用の `visualization` extra を導入して実行します。

```bash
OMP_NUM_THREADS=1 MPLBACKEND=Agg python benchmarks/uq/inverse_posterior.py --output /tmp/inverse-smoke
python benchmarks/ci_validation/inverse_posterior.py /tmp/inverse-smoke
```

研究用には出力先を別にして生成時に `--research` を追加します。
[検証条件](../docs/development/inverse-problems/benchmark-plan.md#phase-19-visualization-and-likelihood-free-artifacts)
と合わせて、試行別の `raw.jsonl`、順位別の `ranks.jsonl`、`summary.json`、
`provenance.json`、`posterior.png` を確認してください。CI の小規模実行は
成果物の整合性を検証します。精度差の解釈には研究用の反復実験を使います。

## Study optimization control

`python benchmarks/advanced_bo/study_optimization_control.py --seeds 0 1 2 --trials 12`
で固定獲得関数、固定・適応スケジュール、再学習間隔、早期終了を比較します。
JSON Lines に評価回数、最良値、単純 regret、実行秒数を出力します。
小規模な合成問題の比較であり、一般的な優越性を保証しません。
