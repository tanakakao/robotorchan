# 9. Active Learning Acquisition

[情報量章](05_information_theoretic.md)と[GP章](../02_gaussian_process.md)の条件付けを前提とします。
観測できる候補点と、予測精度を改善したい目標点の分布を分けて定義します。

## 9.1 BOとALはdecision purposeが違う

~~~text
Bayesian Optimization
    良いdecision / candidateを効率よく見つける

Active Learning
    未知関数やtarget predictionについて効率よく学ぶ
~~~

両者は同じposteriorやoptimizerを使えても、acquisition utilityの意味が違います。
「explorationが強いBO」をそのままALと呼ぶのではなく、何を学習対象にするかを先に決めます。

## 9.2 最適化ではなく学習を目的にする

Bayesian Optimization（BO）と Active Learning（AL）は、どちらも surrogate posterior を使って次の観測点を選べますが、目的が異なります。

```text
Bayesian Optimization
    良い入力・最適値を効率よく見つける

Active Learning
    未知関数や prediction を効率よく学習する
```

BO では objective optimum に関係する領域が重要です。一方、AL では prediction quality、posterior uncertainty、target
distribution 上の情報量などが観測価値になります。

したがって、AL acquisition を「改善量を使わない BO acquisition」と理解するのは不十分です。

## 9.3 Pool-basedとcontinuous-domain AL

候補集合が有限 pool

$$
\mathcal X_{\mathrm{pool}}
=
\{x^{(1)},\ldots,x^{(N)}\}
$$

として与えられる場合、acquisition score を pool 上で評価して選択できます。

一方、連続空間 $`\mathcal X`$ では

$$
x^*
\in
\arg\max_{x\in\mathcal X}\alpha_{AL}(x)
$$

として acquisition optimization が必要です。

理論上同じ acquisition criterion でも、finite-pool selection と continuous optimization では計算方法と重複候補処理が異なります。

## 9.4 Posterior Variance Sampling

最も直接的な uncertainty sampling は posterior variance

$$
\alpha_{\mathrm{Var}}(x)
=
\operatorname{Var}[f(x)\mid\mathcal D_n]
=
\sigma_n^2(x)
$$

を最大化する方法です。

この基準は objective value の大小を使わないため、最適値探索ではなく function learning に自然です。

## 9.5 Posterior Standard Deviation

posterior standard deviation を使えば

$$
\alpha_{\mathrm{Std}}(x)
=
\sigma_n(x)
$$

です。

variance と standard deviation は q=1 の単純 ranking では単調変換なので、同じ maximizer を持ちます。

ただし acquisition value の scale は異なるため、

- 他の score と加算する
- penalty と組み合わせる
- threshold を設ける
- optimization landscape の scaling が影響する

場合には完全に同じ実装的意味になるとは限りません。

## 9.6 Aleatoric noise と epistemic uncertainty

AL で重要なのは、uncertainty の種類を区別することです。

観測モデルを

$$
y(x)=f(x)+\epsilon
$$

とすると、predictive variance は概念的に

$$
\operatorname{Var}[y(x)\mid\mathcal D_n]
=
\operatorname{Var}[f(x)\mid\mathcal D_n]
+
\operatorname{Var}[\epsilon]
$$

と分解できます。ここでは観測ノイズが潜在関数と独立で零平均、分散は既知か固定されていることを仮定します。

追加データで減らしたいのは主に latent function に関する epistemic uncertainty です。

irreducible observation noise が大きい場所を単純に predictive variance が高いという理由だけで選ぶと、何度観測しても十分には減らない
aleatoric uncertainty を追い続ける可能性があります。

したがって「どの posterior variance を acquisition が使っているか」を確認する必要があります。

## 9.7 Pointwise uncertaintyからtarget-region reductionへ

事後分散基準 はその候補自身の uncertainty を評価します。

しかし候補 $`x`$ を観測すると、GP の covariance structure により他の点 $`x'`$ の uncertainty も変化します。

したがって、

```text
その点がどれだけ不確実か
```

と

```text
その点を観測すると領域全体の uncertainty がどれだけ減るか
```

は別の criterion です。

後者を扱うのがintegrated variance reductionの考え方です。

ここで重要なのはcandidate setとtarget / integration setを分けることです。観測可能な場所と、
prediction qualityを改善したい場所は同一である必要がありません。

## 9.8 Integrated Posterior Variance

関心領域または target distribution $`p_T(x)`$ に対する integrated posterior variance を

$$
V_n
=
\int_{\mathcal X}
\sigma_n^2(x)
p_T(x)\,dx
$$

とします。

候補 $`x_c`$ を観測した後の posterior variance を $`\sigma_{n+1}^2`$ とすれば、expected integrated variance
reduction は

$$
\Delta V(x_c)
=
V_n
-
\mathbb E_{Y_{x_c}}
\left[
\int
\sigma_{n+1}^2(x)
p_T(x)\,dx
\right]
$$

です。

Gaussian models の条件によっては posterior covariance update が観測値そのものに依存しないため、この expectation を簡略化できる場合があります。

ハイパーパラメータを固定したGPで、観測前の共分散を $c_n(t,x)$、潜在分散を $v_n(x)$、
独立な新規ノイズの分散を $\tau^2(x)$ とすると、正規分布の条件付けから

$$
v_n(t)-v_{n+1}(t)=\frac{c_n(t,x)^2}{v_n(x)+\tau^2(x)}
$$

となります。分母は観測分散で正と仮定します。
これを目標分布で積分すれば分散削減を得られ、観測値そのものについての期待値は不要です。
バッチ $X$ なら削減量は $C_n(t,X)(K_n(X,X)+R)^{-1}C_n(X,t)$ です。
ここで $R$ は新しい観測のノイズ共分散です。未知のハイパーパラメータを再推定する手順では、この値非依存性は一般に保たれません。

例えば目標点の潜在分散が1で、候補Aの潜在分散4・ノイズ分散100・目標との共分散1なら、
削減は $1/104\simeq0.0096$ です。候補Bが潜在分散1・ノイズ分散0.1・共分散0.8なら、
削減は $0.64/1.1\simeq0.582$ です。候補自身の分散が高い場所が、目標の学習に最も有益とは限りません。

## 9.9 Target distributionの意味

AL の目的は「探索空間全体を均等に学ぶ」とは限りません。

実運用で予測する入力分布を $p_T(x)$ とすれば、target distribution 上で重要な領域へ acquisition を集中できます。

例えば、

- 製造条件として実際に出現する領域
- 将来の deployment distribution
- 特定の ROI
- finite target set

を target として扱えます。

これは BO の optimum-oriented utility とは異なる設計軸です。

## 9.10 Negative Integrated Posterior Variance

最小化したい posterior variance を負号によって最大化問題として扱います。

概念的には

$$
\alpha_{\mathrm{NIPV}}(X)
=
-
\int
\operatorname{Var}
[
f(x)
\mid
\mathcal D_n, X
]
p_T(x)\,dx
$$

です。

ここで観測値を記していない条件付けは、固定したGPで将来の観測位置だけから事後共分散が決まる場合の略記です。
一般のモデルでは将来観測についての期待値も必要です。積分は目標点と重みによって近似できます。

qNIPV の重要な点は、単に q 個の高分散点を選ぶのではなく、candidate set が target region 全体の uncertainty をどのように減らすかを評価することです。

## 9.11 Batch Active Learning

q > 1 の AL でも redundancy が問題になります。

posterior variance の高い点を独立に上位 q 点選ぶと、互いに強く相関した近接点が選ばれる可能性があります。

joint batch criterion は、

$$
X=(x_1,\ldots,x_q)
$$

をまとめて条件付けした後の uncertainty reduction を評価することで、候補間の情報重複を考慮できます。

これは BO の q-acquisition と同じく、「pointwise score 上位 q 点」と「joint q acquisition」が異なることを示します。

## 9.12 Predictive Information Gain

variance reduction は second-order uncertainty を基準にします。

より一般には、候補観測 $`Y_x`$ と target prediction $`Y_T`$ の mutual information

$$
I(Y_x;Y_T\mid\mathcal D_n)
$$

を acquisition value として使えます。

これは

```text
candidate を観測すると
target prediction について
どれだけ情報を得られるか
```

を直接評価します。

Gaussian setting では covariance structure と entropy の関係から、variance reduction と information gain
は密接に関係しますが、概念としては同一ではありません。

## 9.13 EPIG

Expected Predictive Information Gain（EPIG）は、target inputs における predictions と candidate
observation の information gain を target distribution について平均します。

target input を $`x_T\sim p_T`$ とすれば、概念的に

$$
\operatorname{EPIG}(x)
=
\mathbb E_{x_T\sim p_T}
\left[
I(Y_x;Y_{x_T}\mid\mathcal D_n)
\right]
$$

です。

finite target set

$$
T=\{x_T^{(1)},\ldots,x_T^{(M)}\}
$$

と weights $`w_j`$ を使えば、

$$
\operatorname{EPIG}(x)
\approx
\sum_{j=1}^{M}
w_j
I(Y_x;Y_{x_T^{(j)}}\mid\mathcal D_n)
$$

として評価できます。

目標重みは $w_j\ge0,\sum_jw_j=1$ とすれば目標確率分布の近似になります。
また、各目標点の情報量を平均する操作は、目標ベクトル全体との相互情報量とは一般に異なります。

候補観測と一つの目標観測が同時正規分布なら、相関を $\rho(x,t)$ として

$$
I(Y_x;Y_t\mid D)=-\frac12\log(1-\rho(x,t)^2),\qquad
\rho(x,t)=\frac{c_n(x,t)}
{\sqrt{(v_n(x)+\tau^2(x))(v_n(t)+\tau^2(t))}}
$$

です。ここでは二つの将来の測定ノイズを独立とし、$|\rho|<1$ を仮定します。
同じ入力でも、同じ確率変数を両辺へ置くのか、独立なノイズを持つ二回の測定なのかを分けます。
目標が潜在関数値なら分母の目標側ノイズ項はありません。何についての予測を学ぶかが情報量の定義を変えます。

## 9.14 EPIGとEntropy Samplingの違い

candidate 自身の predictive entropy

$$
H(Y_x\mid\mathcal D_n)
$$

を最大化するだけでは、その候補が target predictions に有益かは分かりません。

EPIG は candidate uncertainty ではなく、candidate と target prediction の dependence を評価します。

したがって、

```text
Entropy / Variance Sampling
    candidate 自身がどれだけ不確実か

EPIG
    candidate を知ると target prediction をどれだけ学べるか
```

という違いがあります。

## 9.15 EPIGとMESの違い

どちらも mutual information を使えますが、情報対象が異なります。

```text
MES
    optimum value f* が情報対象
    → Bayesian Optimization

EPIG
    target prediction が情報対象
    → Active Learning
```

したがって information-theoretic acquisition を分類するときは、式に entropy が出てくるかではなく「何について情報を得るのか」を見る必要があります。

## 9.16 RegressionとClassification

AL は regression だけでなく classification でも重要です。

classification では、

- predictive entropy
- BALD
- margin uncertainty
- probability variance
- expected information gain

などが利用されます。

ただし classification posterior は Gaussian regression posterior と同じ構造ではありません。latent function
uncertainty、class probability uncertainty、label entropy を区別する必要があります。

## 9.17 Distribution shift

target distribution $`p_T`$ が deployment distribution と一致しない場合、target-aware AL は誤った領域を重視する可能性があります。

また pool distribution と target distribution が異なる場合、

```text
どこから観測できるか
```

と

```text
どこで予測精度が必要か
```

を分離する必要があります。

これは covariate shift を伴う experimental design において重要です。

## 9.18 Cost-aware Active Learning

観測点ごとに評価コストが異なる場合、information gain だけでなく cost も考慮できます。

例えば概念的には

$$
\frac{\text{expected information gain}}
{\text{evaluation cost}}
$$

のような utility が考えられます。

ただし単純な ratio が常に最適とは限りません。cost-aware decision は budget、terminal objective、fidelity structure に依存します。

Multi-Fidelity BO の value-of-information / cost の考え方とは関連しますが、AL では target prediction learning
が最終目的です。

## 9.19 Stopping criterion

AL では optimum discovery 以外の stopping rule が自然です。

例えば、

- maximum posterior variance が閾値以下
- integrated posterior variance が十分小さい
- expected information gain が小さい
- target-set predictive uncertainty が要求値以下
- labeling / experiment budget を使い切った

などがあります。

acquisition criterion と stopping criterion は別の責務ですが、同じ uncertainty objective に基づいて設計できる場合があります。

## 9.21 この章で覚えておくこと

能動学習は何を効率よく予測したいかから効用を定めます。
候補自身の分散と、観測後に目標領域で減る分散は異なり、観測ノイズと相関が両者の違いを生みます。
固定したGPの分散更新と、ハイパーパラメータも再推定する手順を区別します。

EPIGは目標予測との情報利得を平均し、候補自身のエントロピーや最適値に関するMESとは対象が異なります。
GPの潜在分散、アンサンブルの不一致、分類の確率不確実性を同じ尺度とみなしません。

## 9.22 まとめ

Active Learning acquisition は「どこが最適か」ではなく「何を効率よく学びたいか」から設計します。

```text
事後分散基準 / 事後標準偏差基準
    candidate 自身の uncertainty

Integrated variance / qNIPV
    target region 全体の uncertainty reduction

EPIG
    target prediction についての information gain
```

target distribution を明示すると、単なる空間充填ではなく deployment に必要な prediction quality を直接意識できます。

次章 [Level-set](10_level_set.md) では、関数全体ではなく指定した response level の境界を学ぶ acquisition を扱います。

## References

- Bickford Smith, F. et al. (2023), *Prediction-Oriented Bayesian Active Learning*. AISTATS.
  EPIGはモデルパラメータではなく目標入力での予測を情報対象とする。
- Kirsch, A., Rainforth, T., and Gal, Y. (2021), *Test Distribution-Aware Active Learning: A
  Principled Approach Against Distribution Shift and Outliers*. arXiv:2106.11719.
  目標分布を考慮した予測情報利得の議論を参照。


## 物理知識を用いた情報獲得

観測履歴を D、実験条件の集合を X、新規観測を Y_X、物理パラメータを θ とする。
物理パラメータの同定では、予測応答の不確実性ではなく相互情報量
I(θ; Y_X | D) を最大化する。

### 線形ガウス実験計画

事後分布 θ | D ~ N(m, P)、条件付き観測 Y_X = A_X θ + b_X + ε、
ε ~ N(0, R_X) とし、ε は θ と独立とする。
A_X は q × p の感度行列、P は p × p のパラメータ事後共分散、
R_X は q × q の条件付き観測共分散である。
ガウス分布のエントロピー差から

$$
I(\theta;Y_X\mid D)
=\frac12\log\frac{\det(R_X+A_X P A_X^\top)}{\det R_X}
=\frac12\log\frac{\det P}{\det(P^{-1}+A_X^\top R_X^{-1}A_X)^{-1}}.
$$

これは線形ガウス条件下で厳密であり、q 点の相関を含む。
非線形校正では事後平均における条件付き予測平均の Jacobian を A_X とし、
R_X を同じ座標で固定する局所近似となる。パラメータ依存の共分散からの情報は
この近似に含まれない。構造誤差を持つ場合は既観測で条件付けた共分散を用いる。
単一点・等分散の場合、情報量は A_X P A_X^T の単調関数であるため、
この成分の予測分散最大化と選択順位が一致する。

### 粒子と方程式構造

有限仮説 h の事後重みを w_h、条件付き観測密度を p_h(y) とすると、

$$
I(h;Y_X\mid D)=\sum_h w_h\int p_h(y)
\log\frac{p_h(y)}{\sum_j w_j p_j(y)}\,dy.
$$

各密度を共同ガウス分布とし、固定標準正規乱数を用いた Monte Carlo 積分で
評価する。有限標本の推定値は厳密な非負性や下界を保証しない。
方程式構造 g に複数のパラメータ粒子が属する場合は、
W_g = sum_{h in g} w_h として条件付き混合密度
p_g(y) = sum_{h in g} w_h p_h(y) / W_g を構成し、上式の h を g に置き換える。
これにより同じ方程式内の係数不確実性と方程式間の識別を区別する。
観測後は w_h に条件付き尤度 p_h(y) を掛けて正規化する。
相関観測では独立尤度の積で代用してはならない。

### 予測・境界・部分観測との違い

物理平均関数を持つ GP でも、予測対象に対する EPIG や境界に対する
Straddle の定義自体は変わらない。部分観測ではマスク M が選ぶ観測成分
Y_{X,M} と予測対象との情報量を測定費用で割る設計が可能である。
これはパラメータ EIG や方程式識別 EIG と異なる情報対象を持つ。
情報量/費用の逐次最大化は有限予算全体の最適性を保証しない。

実装上の適用範囲と使用例は[利用ガイド](../../guide/acquisition/09_active_learning.md)を参照する。


### ベイズ型 A・D・E・c・G・I 最適実験計画

上記の線形ガウスモデルでは、観測後のパラメータ共分散は観測値によらず

$$
P_X=(P^{-1}+A_X^\top R_X^{-1} A_X)^{-1}
$$

となる。固定の正定値事前共分散 $P$ に対する D 最適性（$\log\det P_X$ の最小化）は
既存のパラメータ EIG の最大化と同値である。その他の基準は次の損失を最小化する。

| 基準 | 損失 |
| --- | --- |
| A | $\operatorname{tr}(P_X)$ |
| E | $\lambda_{\max}(P_X)$ |
| c | $c^\top P_X c$ |
| G | $\max_j a_j^\top P_X a_j$ |
| I | $\sum_j w_j a_j^\top P_X a_j$ |

$c$ は一つの線形汎関数、$a_j$ は固定予測対象の感度、$w_j$ は非負かつ和が1の重み。
G は有限参照集合上の最大値、I はその重み付き平均である。
観測側の $A_X,R_X$ と予測側の $a_j$ を区別する。
予測側は潜在線形応答の分散であり、新規観測ノイズは含めない。
A/E はパラメータの単位や座標に依存するため、必要に応じて事前に尺度を定義する。
D は情報量（nats）、他は分散損失の削減量であり、異なる基準の数値を直接比較しない。
非線形モデルで感度を固定する場合は局所近似にすぎず、
一般の非ガウス事後期待損失を計算しているわけではない。
反復測定を含む正確なバッチ設計では共同ノイズ共分散を指定し、
独立観測の場合だけ対角行列を用いる。E/G は最大値で非滑らかになることがある。

GP予測領域全体の分散を最小化する場合は、BoTorch native の
qNegIntegratedPosteriorVariance を利用する。有限次元パラメータ設計の I 基準と
同じ目的を持つが、一般のGPの共分散を有限線形パラメータのみに置き換えるものではない。

参考: Chaloner and Verdinelli (1995), Bayesian Experimental Design: A Review,
[DOI](https://doi.org/10.1214/ss/1177009939);
Huan, Jagalur and Marzouk (2024), Optimal experimental design: Formulations and
computations, [DOI](https://doi.org/10.1017/S0962492924000023).

### 一般尤度のベイズ期待情報利得

現在の観測履歴で条件付けたパラメータ分布を $p(\theta)$、共同実験条件を $X$、
観測尤度を $p(y\mid\theta,X)$ とする。連続観測なら積分、離散観測なら総和により
周辺観測分布 $p(y\mid X)=\int p(y\mid\vartheta,X)p(\vartheta)d\vartheta$ を得る。
期待情報利得は

$$
U(X)=\mathbb E_{\theta\sim p(\theta),\,y\sim p(y\mid\theta,X)}
\left[\log p(y\mid\theta,X)-\log p(y\mid X)\right].
$$

ガウス近似を必要としないが、周辺観測密度の積分が計算上の課題になる。
外側に $N$ 組の $(\theta_i,y_i)$、独立な内側に $M$ 個の $\vartheta_j$ を用意すると、
Nested Monte Carlo（NMC）推定量は

$$
\widehat U_{\rm NMC}(X)=\frac1N\sum_{i=1}^N
\left[\log p(y_i\mid\theta_i,X)-
\log\left(\frac1M\sum_{j=1}^M p(y_i\mid\vartheta_j,X)\right)\right].
$$

対数の凹性により、独立な内側標本で有限の期待値が存在する場合、
内側積分の近似は期待値として上方バイアスを生む。
同じ内側標本を外側の全観測で共用しても期待値の議論は同じだが、標本間の依存が生じる。
誤差は単純な外側標本数だけで評価できない。
内側の尤度がすべてゼロになる離散モデルでは対数周辺尤度が発散し得る。

Prior Contrastive Estimation（PCE）は分母に生成パラメータ自身も含める。

$$
\widehat U_{\rm PCE}(X)=\frac1N\sum_{i=1}^N
\log\frac{(M+1)p(y_i\mid\theta_i,X)}
{p(y_i\mid\theta_i,X)+\sum_{j=1}^M p(y_i\mid\vartheta_j,X)}.
$$

独立同分布の対照標本を使うと期待値として真の情報利得の下界となり、
各対数比は $\log(M+1)$ 以下である。有限標本の実現値の非負性や下界は保証されない。
NMCとPCEは周辺密度の計算を対数空間で行うことで数値安定性を高められる。
固定乱数で候補を比較すると最適化中の変動を抑えられるが、
最終候補の評価には独立な乱数で再評価することが望ましい。

例えば二値観測なら Bernoulli 尤度、計数観測なら Poisson 尤度を使える。
非ガウス観測でも共同尤度の定義は必要であり、条件付き独立の場合だけ
各観測の尤度の積に分解できる。連続観測の再パラメータ化が可能なら
経路微分で設計を最適化できる。離散観測の閾値サンプリングをそのまま微分すると
観測分布の変化による項を欠くため、有限候補探索や勾配不要の最適化が必要になる。
計算量は尤度評価の $O(NM)$ に依存し、設計バッチ・観測次元によってメモリも増える。

参考: Rainforth et al. (2018), On Nesting Monte Carlo Estimators, ICML;
Foster et al. (2020), A Unified Stochastic Gradient Approach to Designing Bayesian-Optimal Experiments,
AISTATS, [PMLR](https://proceedings.mlr.press/v108/foster20a.html).

### 変分事後近似と重要度サンプリングによる EIG

一般尤度の情報利得は、事後分布 $p(\theta\mid y,X)$ を使って
$U(X)=E[\log p(\theta\mid y,X)-\log p(\theta)]$ とも書ける。
正規化された近似事後分布 $r(\theta\mid y,X)$ を用いると

$$
L_{\rm post}(X)=E[\log r(\theta\mid y,X)-\log p(\theta)]
=U(X)-E_y[D_{\rm KL}(p(\theta\mid y,X)\|r(\theta\mid y,X))].
$$

これは Barber–Agakov 型の変分下界である。
近似事後をシミュレーション標本で学習して近づければ下界を改善できる。
評価時に同じ標本へ過適合すると有限標本による評価が楽観的になり得るため、
学習・評価用乱数を分ける。事後の支持を近似分布が覆うことも重要である。

Variational Nested Monte Carlo（VNMC）は近似事後を提案分布として使い、
$\vartheta_j\sim r(\cdot\mid y,X)$ に対して重要度

$$
w_j=\frac{p(y\mid\vartheta_j,X)p(\vartheta_j)}
{r(\vartheta_j\mid y,X)}
$$

を計算する。周辺尤度を $M^{-1}\sum_jw_j$ で推定し、NMC の分母に用いる。
提案分布が必要な支持を覆い、独立標本で期待値が存在する場合は
対数の凹性から期待値として上界になる。
近似事後が真の事後と一致すると各重要度は真の周辺尤度となる。

Adaptive Contrastive Estimation（ACE）は生成パラメータ $\theta_0$ に
対応する重要度 $w_0$ も加える。

$$
L_{\rm ACE}(X)=E\left[
\log p(y\mid\theta_0,X)
-\log\left(\frac{w_0+\sum_{j=1}^{M}w_j}{M+1}\right)
\right].
$$

生成標本は現在の事前分布と尤度から、対照標本は観測に条件付けた
提案分布から取得する。この下界は独立な対照標本などの仮定の下で期待値について成立し、
一回の Monte Carlo 推定値の上下関係を保証しない。
提案分布が現在の事前分布なら PCE に帰着する。
提案分布が真の事後なら3種類の推定量は標本ごとに一致する。
観測サンプリングと提案サンプリングの双方に再パラメータ化が可能なら
経路微分による設計最適化を行える。固定乱数は最適化の安定化に役立つが、
独立標本による最終評価を推奨する。

参考: Foster et al. (2019), Variational Bayesian Optimal Experimental Design,
[arXiv](https://arxiv.org/abs/1903.05480);
Foster et al. (2020), A Unified Stochastic Gradient Approach to Designing
Bayesian-Optimal Experiments, [PMLR](https://proceedings.mlr.press/v108/foster20a.html).

### 目的量とモデル構造に対する実験計画

パラメータ全体ではなく、目的量 $Z=g(\theta)$ を学ぶ場合、
観測による情報の対象を $I(Z;Y_X)$ に変更する。
決定論的な $g$ に対してデータ処理不等式より
$I(Z;Y_X)\le I(\theta;Y_X)$ であり、最適な実験条件は一般に異なる。
例えば反応速度の特定温度での値や材料強度の規格超過を学ぶ場合、
それ以外の係数を識別する実験の価値は低くなり得る。

有限パラメータ事後の粒子 $\theta_h$ と正規化重み $w_h$ を考える。
離散目標 $z_h=g(\theta_h)$ では

$$
p(y\mid Z=z,X)=\frac{\sum_{h:z_h=z}w_hp(y\mid\theta_h,X)}
{\sum_{h:z_h=z}w_h}
$$

を使い、目的量と観測の相互情報量を評価する。
モデル識別では $z_h$ をモデル番号とし、モデル内の係数不確実性を
混合尤度で周辺化する。連続目標を区間化した場合は区間番号の情報であり、
元の連続変数の相互情報量とは区別する。

連続またはベクトル目的量について、二乗誤差損失を採用すると
事後平均が最適な推定値になる。期待分散減少は全分散の法則から

$$
\operatorname{tr}\operatorname{Cov}(Z)
-E_y[\operatorname{tr}\operatorname{Cov}(Z\mid y,X)]
=E_y[\|E[Z\mid y,X]-E[Z]\|^2].
$$

事後平均は各粒子の目的量 $g(\theta_h)$ を観測尤度で再重み付けして求める。
非線形目的量も粒子ごとに直接評価でき、局所線形化を必要としない。
ただし有限粒子事後の近似精度に依存し、成分ごとの単位・尺度は事前に揃える必要がある。
これは情報量ではなく二乗誤差の削減である。
両目的とも観測を共同尤度から生成し、有限粒子について正確な混合密度を
計算した上で観測について Monte Carlo 積分する。

### 意思決定を目的とした実験計画：EVSI とベイズリスク

パラメータを正確に推定すること自体ではなく、観測後の意思決定の改善を
目的にする場合は、終端行動 $a\in\mathcal A$ と効用 $u(a,\theta)$ を定義する。
現在の最適期待効用は $V_0=\max_{a\in\mathcal A}E_\theta[u(a,\theta)]$ であり、
観測 $y$ を得た後の最適期待効用は

$$
V(y,X)=\max_{a\in\mathcal A}E_{\theta\mid y,X}[u(a,\theta)]
$$

である。標本情報の期待価値（Expected Value of Sample Information, EVSI）は

$$
\operatorname{EVSI}(X)=E_{Y_X}[V(Y_X,X)]-V_0.
$$

損失 $\ell(a,\theta)$ を使う場合、$u=-\ell$ と置けば、現在の最小期待損失から
観測後の最小期待損失の期待値を引いたベイズリスク削減と等価になる。
最適化は観測ごとに行う必要があり、期待値と最大化の順序は交換できない。

有限の事後粒子と固定行動集合を用いれば、各粒子・行動の効用表を作成し、
観測尤度によって粒子重みを更新して行動ごとの事後期待効用を計算できる。
有限粒子に関する周辺化は厳密であるが、観測期待値は Monte Carlo 近似となる。

完全情報の期待価値（Expected Value of Perfect Information, EVPI）は

$$
\operatorname{EVPI}=E_\theta[\max_a u(a,\theta)]-V_0.
$$

真の観測期待値に対して $0\le\operatorname{EVSI}(X)\le\operatorname{EVPI}$ が成立する。
有限観測標本での推定値にはこの不等式が必ずしも成立しない。
観測しても最適行動が変わらない場合、真の EVSI はゼロになる。

例えば品質検査では誤廃棄と不良流出の損失を別々に設定できる。
同じ情報利得を持つ実験でも、意思決定の境界に関係する観測ほど価値が高い。
効用と損失の単位は相互情報量の nats とは異なる。
固定した終端行動集合の一段階意思決定を対象とし、実験費用は別途考慮する。
費用を効用と同じ単位で表せる場合は EVSI から差し引いて純価値を評価できる。

### 費用・混合変数・観測選択を伴う実験計画

実験条件 $X$ に加えて測定項目・センサ・忠実度・反復回数を設計変数にできる。
例えば各行が一つの測定操作を表し、連続条件と測定項目のカテゴリ番号を含む。
共同尤度 $p(y\mid\theta,X)$ は実際に選択した観測だけを記述する。
相関する測定を独立な情報量の和で代用してはならない。

決定論的な共同実験費用を $C(X)>0$ とすると、情報量などの効用 $U(X)$ に対して
費用当たり効用 $U(X)/C(X)$ を最大化することができる。
また効用と費用の換算係数 $\lambda\ge0$ を定義すれば
純効用 $U(X)-\lambda C(X)$ を最大化できる。
固定予算 $B$ のもとでは $C(X)\le B$ を制約として効用を最大化する問題も考えられる。
これらは一般には異なる最適解を持ち、比率最大化は有限予算全体の最適性を保証しない。
共同費用には準備費など、各点の費用を単純加算できない項も含められる。

評価待ち実験 $P$ が存在するとき、新規実験の追加効用を
$U(X\cup P)-U(P)$ とすることで、既に支払った費用を再計上しない。
情報量の場合には真の期待値に対して条件付き相互情報量となる。
有限乱数推定では差が負になることもあり、推定値を強制的にゼロへ切り上げない。
未観測の結果を得た後の逐次意思決定とは異なる。

カテゴリ変数は意味のない中間値を取らないよう離散集合から選ぶ。
測定項目数が変化する場合は、一行一観測などの固定形状の符号化を利用するか、
異なる共同観測形状を持つ設計を別々に評価する。

### 逐次・先読み・ロバスト実験計画

逐次実験計画では観測後に現在のパラメータ事後を更新する。
有限粒子に対する対数重みの更新は

$$
\log w_h^{\rm new}
=\log w_h+\log p(y\mid \theta_h,X)
-\log\sum_j w_jp(y\mid\theta_j,X)
$$

である。既観測で条件付けた尤度を用いる。
粒子の支持は変化しないので、粒子の退化に対しては外部の再サンプリングや
事後推論が必要になる。

二段階先読みでは、第一段階の実験 $X$ の観測 $Y$ に応じて、
第二段階の実験 $b$ を有限候補集合 $\mathcal B$ から選ぶ。
終端効用を $V(\pi)=\max_a E_{\theta\sim\pi}u(a,\theta)$ とすると、
停止を許す場合の第一段階の価値は

$$
E_Y\left[\max\left\{
 V(\pi_Y),\ \max_{b\in\mathcal B}
 \left(E_{Z\mid Y,b}V(\pi_{Y,Z})-c(b)\right)
\right\}\right]-V(\pi).
$$

第一段階費用は別途控除する。
第二段階の最大化が第一段階観測の期待値の内側にあることが、
固定された共同実験と適応的実験計画の違いである。
二段階の観測はパラメータ粒子を条件として独立と仮定する。
有限粒子に対する条件付き混合重みは厳密に計算し、
各段階の観測期待値を別々の固定乱数で近似する。
有限標本の最大化による楽観的バイアスと計算量に注意する。

事前分布・尤度・効用に複数のシナリオ $s$ がある場合、
各シナリオの実験価値 $U_s(X)$ を比較可能な単位で計算し、

$$
\max_X \min_s U_s(X)
$$

を解けば有限シナリオの最悪ケース実験計画となる。
平均や下側リスクによる集約も可能である。
これは混合事前分布に対する情報利得とは異なり、
連続的な分布曖昧性集合に対する厳密な最悪分布の探索でもない。

### シミュレーションと物理モデルの接続

物理応答を観測平均とし、測定誤差・モデル不一致を共同観測共分散として扱うことで、既存の EIG・EVSI を利用できる。時系列・複数センサの観測は一つのイベントにまとめ、相関を保持する。因果モデルの場合は介入後の観測分布を明示する必要があり、観察条件付き分布で代用してはならない。尤度を評価できないシミュレータは正規近似などの明示的な観測モデルが必要であり、近似の妥当性は別途検証する。

### 評価設計の共通原則

推定誤差の比較には同一の情報量参照値を、実験選択の比較には選択候補の参照効用と最適候補の参照効用との差を使用する。意思決定問題では同一の終端効用と費用を適用する。異なる事前分布の EVSI はそれぞれの基準効用からの増分であり、増分の最悪ケース最大化と絶対終端効用の最悪ケース最大化は一般に異なる。先読みの有効性は貪欲設計と異なる選択が必要な問題で評価し、頑健化の有効性は誤指定条件と共通の実行方策で評価する。
