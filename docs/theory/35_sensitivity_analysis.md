# 感度分析（Sensitivity Analysis）

感度分析は、応答の変化・ばらつき・分布の形に対して各入力がどの程度関係するかを調べる方法である。[不確実性定量化](34_uncertainty_quantification.md) が出力側の分布を求めるのに対し、感度分析は入力側へその情報を帰属させる。ただし「寄与」の定義は方法により異なり、統計的関連が因果的な介入効果を意味するわけではない。

[実装ガイド](../guide/35_sensitivity_analysis.md)・[Notebook 102](../../examples/notebooks/102_sensitivity_analysis.ipynb)

## 感度分析の対象と入力分布

$X=(X_1,\ldots,X_d)\sim p_X$ を入力、$Y=f(X)$ をスカラー応答とする。GPを利用する場合、特に断らない限り $f$ は学習済み事後平均 $m_{\mathcal D}$ を表す。潜在関数全体の事後感度は後述する。複数出力の場合は目的の応答または明示的なスカラー量を選ぶ。

局所感度は一つの設計点付近を対象とする。一方、大域感度は入力分布の全体にわたる応答を解析する。入力分布・公差・探索領域を変えると、同じ関数に対する大域感度の順位も変わり得る。独立性を仮定する分散分解、従属入力を扱う統計的配賦、分布ベースの関連性を混同しないことが重要である。

## 局所感度とDGSM

### 局所微分と尺度

$f$ が $x$ の周りで微分可能なら、微小変化 $\delta x$ に対する一次近似は

$$
f(x+\delta x)-f(x)\approx \nabla f(x)^\top\delta x
=\sum_{i=1}^{d}\frac{\partial f}{\partial x_i}(x)\delta x_i.
$$

偏微分 $g_i(x)=\partial f/\partial x_i$ は他の座標を固定したときの変化率である。自動微分が使えない決定論的モデルでは中心差分

$$
g_i(x)\approx \frac{f(x+h e_i)-f(x-h e_i)}{2h}
$$

で近似できる。十分に滑らかな関数なら打切り誤差は $O(h^2)$ だが、$h$ が小さすぎると丸め・評価誤差の影響が大きくなる。両側の摂動が定義域内にある必要がある。カテゴリコードや離散フィデリティを連続変数のように微分してはいけない。

微分は単位に依存する。例えば長さを mm から m に変えると変化率の数値も変わる。$z_i=(x_i-\mu_i)/s_i$ と標準化した場合は $\partial f/\partial z_i=s_i\partial f/\partial x_i$ である。元の座標での微分と標準化座標での微分の意味を区別する。

### Derivative-based Global Sensitivity Measure（DGSM）

DGSMは局所微分の二乗を入力分布全体で平均する。

$$
\nu_i=E_X[g_i(X)^2],\qquad
\widehat\nu_i=\frac1N\sum_{j=1}^{N}g_i(x^{(j)})^2.
$$

正負の勾配が相殺されず、変化の急な領域を強く反映する。微分単位の二乗を持ち、和が1になる寄与率ではない。相関入力の分布の下でも平均は計算できるが、それを独立入力のSobol指標と同一視できない。

独立入力で各周辺分布が Poincaré 不等式 $\operatorname{Var}(g(X_i))\le C_i E[g'(X_i)^2]$ を満たし、$f$ が適切な微分可能性と可積分性を持つとき、他変数を固定した条件付き分散にこの不等式を適用できる。$V=\operatorname{Var}(Y)>0$ とすれば後述の全効果指標は

$$
T_i=\frac{E_{X_{-i}}[\operatorname{Var}_{X_i}(f(X)\mid X_{-i})]}{V}
\le\frac{C_i\nu_i}{V}.
$$

一様分布 $U[a,b]$ では $C_i=(b-a)^2/\pi^2$、正規分布 $\mathcal N(\mu,\sigma^2)$ では $C_i=\sigma^2$ を使用できる。この上界は重要でない変数を選別する根拠になるが、DGSM値の大小が全効果指標の順序と一致する保証はない。現在のDGSMは導関数の平均二乗を返し、上界を自動的に計算・認証するものではない。

## Morris法：大域的なスクリーニング

連続変数を $z_i\in[0,1]$ に正規化し、ある大きさ $\Delta$ の1変数摂動に対する elementary effect を

$$
EE_i(z)=\frac{f(z+\Delta e_i)-f(z)}{\Delta}
$$

とする。ここで $f(z)$ は正規化座標に対応する物理入力で評価した応答である。負方向の移動も符号付きの距離で割り、増加方向の効果に揃える。

Morris軌跡は $p$ 水準の格子上を一度に一座標だけ動かし、全 $d$ 座標を1回ずつ変える。偶数水準 $p$ の場合に $\Delta=p/[2(p-1)]$ を選び、開始点、移動順序、方向をランダム化する。$r$ 本の軌跡では $r(d+1)$ 回の評価を行う。

$$
\mu_i=\frac1r\sum_{k=1}^{r}EE_i^{(k)},\qquad
\mu_i^*=\frac1r\sum_{k=1}^{r}|EE_i^{(k)}|,\qquad
\sigma_i=\sqrt{\frac1{r-1}\sum_{k=1}^{r}(EE_i^{(k)}-\mu_i)^2}.
$$

$\mu_i$ は応答増減の方向を、$\mu_i^*$ は相殺されない効果の大きさを、$\sigma_i$ は位置による効果の違いを示す。大きい $\sigma_i$ は非線形性または交互作用、あるいは両方を示唆するが、それらを一意に分離できない。線形モデルであれば効果は物理座標の傾きと変数範囲の積になるため、局所微分とは尺度が異なる。

Morris法は多変数の初期 screening に向く。通常の連続・独立で一様な範囲を対象とし、任意の相関分布に沿った軌跡や最適化済み軌跡の生成、厳密な分散分解は現在の実装では行わない。

## 分散分解

### Functional ANOVAとSobol指標

独立入力、二乗可積分な応答を仮定すると、$f$ は各変数部分集合 $u\subseteq\{1,\ldots,d\}$ に対して

$$
f(X)=f_\emptyset+\sum_{u\ne\emptyset}f_u(X_u)
$$

と直交分解できる。$f_\emptyset=E[f]$、各項は

$$
f_u(X_u)=E[f(X)\mid X_u]-\sum_{v\subsetneq u}f_v(X_v)
$$

で定義し、それぞれの変数について周辺積分がゼロになる。入力の独立性から異なる集合の項は直交し、

$$
V=\operatorname{Var}(Y)=\sum_{u\ne\emptyset}V_u,\qquad
V_u=E[f_u(X_u)^2].
$$

一次指標 $S_i$ と全効果指標 $T_i$ は

$$
S_i=\frac{V_{\{i\}}}{V}
=\frac{\operatorname{Var}(E[Y\mid X_i])}{V},\qquad
T_i=\sum_{u\ni i}\frac{V_u}{V}
=1-\frac{\operatorname{Var}(E[Y\mid X_{-i}])}{V}.
$$

一次は単独寄与、全効果はその変数を含む全交互作用を加えた寄与である。$0\le S_i\le T_i\le1$、$\sum_i S_i\le1$、$\sum_i T_i\ge1$ が成立し、加法モデルでは $S_i=T_i$ となる。ただし $T_i-S_i$ はその変数が関与する全次数の交互作用であり、特定の2変数間の交互作用を表すわけではない。分散ゼロでは指標は定義できない。

### Pick-freeze推定量

同じ独立入力分布から作った基準設計行列 $A,B$ と、$A$ の第 $i$ 列だけを $B$ の対応列で置き換えた $C_i$ を用いる。応答ベクトルの要素を $a_j,b_j,c_{ij}$ とする。

$B$ と $C_i$ は第 $i$ 座標が同じで残りは独立なので、独立MCの母集団では $\operatorname{Cov}(b,c_i)=\operatorname{Var}(E[Y\mid X_i])$ である。一方 $A$ と $C_i$ は第 $i$ 座標以外が同じであり、

$$
\frac12 E[(c_i-a)^2]=E_{X_{-i}}[\operatorname{Var}(Y\mid X_{-i})].
$$

この恒等式に基づき、$A,B$ の応答を合わせた平均を $m$、経験分散を $\widehat V$ とすると、中心化Saltelli一次推定量・Jansen全効果推定量は

$$
\widehat S_i=\frac{\sum_j(b_j-m)(c_{ij}-a_j)}{N\widehat V},
\qquad
\widehat T_i=\frac{\sum_j(c_{ij}-a_j)^2}{2N\widehat V}.
$$

定数を引くことで応答原点の影響を除きやすくなる。$N$ は各行列の行数で、全ての一次・全効果指標を計算するには $N(d+2)$ 回の評価が必要となる。QMCでは $2d$ 次元の共同設計を作り、その前半を $A$、後半を $B$ とする。

有限標本の比率推定量は厳密に不偏ではなく、一次推定値が負、全効果が1を超える、一次が全効果を上回る、といった結果も数値誤差により起こり得る。切り詰めは誤差を隠すため、収束を複数の標本数・独立設計で検証する。相関入力に列交換をそのまま適用すると本来の共同分布を壊してしまう。

### PCEとの関係

独立入力の正規直交多項式カオス展開では、ある多重指数 $\boldsymbol\alpha$ の非ゼロ成分集合を $\operatorname{supp}(\boldsymbol\alpha)$ とすると、展開応答の分散成分は

$$
V_u^{(r)}=\sum_{\operatorname{supp}(\boldsymbol\alpha)=u}c_{\boldsymbol\alpha}^2.
$$

一次は支持集合が $\{i\}$ の係数、全効果は $i$ を含む係数の二乗和を展開分散で割ることで求められる。これは直交性を利用できる場合の理論的関係であり、相関入力を白色化したPCEの寄与は元の物理座標へのSobol指標ではない。現在のSobol APIは前述の pick-freeze 法を利用する。

### 手計算例：交互作用

$X_1,X_2$ が独立に $U[-1,1]$ に従い、

$$
f(X)=X_1+2X_2+3X_1X_2
$$

とする。$E[X_i]=0$ より各項は直交する。分散成分は $V_1=1/3$、$V_2=4/3$、$V_{12}=1$、全分散は $8/3$ である。

| 指標 | 入力1 | 入力2 |
| --- | ---: | ---: |
| 一次Sobol | 0.125 | 0.500 |
| 全効果Sobol | 0.500 | 0.875 |
| 全効果－一次 | 0.375 | 0.375 |

一次を合計すると0.625であり、残り0.375が交互作用に相当する。全効果の合計は1.375である。交互作用の寄与が二つの変数に重複計上されるため、異常ではない。

## 依存入力と分布ベースの指標

### Shapley効果

相関入力では、一つの入力を知ることで他の入力についても情報が得られる。独立性を仮定したANOVA分解を直接適用する代わりに、集合 $S$ の情報によって説明できる分散を

$$
v(S)=\frac{\operatorname{Var}(E[Y\mid X_S])}{V},\qquad
v(\emptyset)=0,\quad v(D)=1
$$

と定義し、Shapley効果を次式で配賦する。

$$
\phi_i=\sum_{S\subseteq D\setminus\{i\}}
\frac{|S|!(d-|S|-1)!}{d!}
\left[v(S\cup\{i\})-v(S)\right].
$$

重みは、入力の全ての順序を等確率で考えたとき、変数 $i$ より前の集合が $S$ である確率である。厳密な条件付き分散に基づく値では $\phi_i\ge0$、$\sum_i\phi_i=1$ が成立する。独立入力のANOVAでは $\phi_i=\sum_{u\ni i}(V_u/V)/|u|$ となり、交互作用を関与する変数へ等分する。前の例では $(0.3125,0.6875)$ である。

### 条件付き pick-freeze とGaussian入力

$X$ と $\widetilde X$ が $X_S$ を共有し、残りの座標は $X_S$ の下で条件付き独立な標本とする。同じ条件付き分布の2標本の差の二乗の半分が条件付き分散の期待値になるため

$$
v(S)=1-\frac{E[(f(X)-f(\widetilde X))^2]}{2V}
$$

である。独立入力なら共有する座標以外を別標本から置換できる。相関Gaussianでは、$R=D\setminus S$ とし、平均・共分散を部分ブロックに分割すると、

$$
\begin{aligned}
X_R\mid X_S=x_S&\sim\mathcal N(\mu_{R|S},\Sigma_{R|S}),\\
\mu_{R|S}&=\mu_R+\Sigma_{RS}\Sigma_{SS}^{-1}(x_S-\mu_S),\\
\Sigma_{R|S}&=\Sigma_{RR}-\Sigma_{RS}\Sigma_{SS}^{-1}\Sigma_{SR}.
\end{aligned}
$$

この条件付き分布から再標本化することで共同分布を保つ。実装では入力座標を $S,R$ 順に並べ直した Cholesky 因子を使い、Schur補行列の直接減算を避ける。全ての部分集合を列挙するため評価回数は $N2^d$ であり、高次元では顕著に増える。有限標本で負の配賦が出る可能性がある。端点を0と1に固定する構成により和は1になるが、それ自体は精度の証明ではない。

例えば標準正規入力 $X_1,X_2$ の相関が $\rho$ で、応答が $Y=X_1$ だけに依存する場合、$E[Y\mid X_2]=\rho X_2$ である。従って $v(\{1\})=1$、$v(\{2\})=\rho^2$ で、

$$
\phi_1=1-\frac{\rho^2}{2},\qquad
\phi_2=\frac{\rho^2}{2}.
$$

$\rho=0.8$ なら $(0.68,0.32)$ である。第二変数が応答式に含まれなくても情報寄与が生じる。これは相関の効果であり、$X_2$ を強制的に変更した場合の介入効果を意味しない。現行の条件付きサンプリングは独立入力または非退化Gaussian入力を対象とし、任意の非Gaussian依存構造は扱わない。

### PAWN：出力CDFに基づく感度

分散だけでは多峰性や裾の変化を表しにくいことがある。PAWNは周辺出力CDF $F_Y(y)$ と、入力 $X_i$ をある値に条件づけた出力CDFの差を Kolmogorov–Smirnov 距離で測る。有限標本では入力を経験分位点によりビン $B_{ij}$ に分け、

$$
D_{ij}=\sup_y |F_Y(y)-F_{Y\mid X_i\in B_{ij}}(y)|
$$

を経験CDFで推定する。ビン間の中央値、平均、最小・最大、標準偏差が感度の要約となる。$0\le D_{ij}\le1$ で、大きい値は当該条件で出力の分布形状が大きく異なることを示す。ビン数が多すぎると各条件の標本数が不足し、少なすぎると局所差を平均化してしまう。同じ入力値を不自然に分割せず、空ビンは除外する。ビンごとの標本数と距離を点検する必要がある。

### HSIC：カーネルに基づく依存度

Hilbert–Schmidt Independence Criterion（HSIC）は、入力と出力を再生核Hilbert空間へ写したときの共分散作用素のHilbert–Schmidtノルムの二乗によって依存度を測る。Gaussian RBFなど適切な特性カーネルを使うと、母集団HSICのゼロは独立性に対応する。

対応する $N$ 標本から一つの入力座標に対するGram行列 $K$ と出力のGram行列 $L$ を構成する。例えば

$$
K_{jk}=\exp\left(-\frac{(x_{ji}-x_{ki})^2}{2\ell_x^2}\right),
\qquad H=I-\frac1N\mathbf1\mathbf1^\top.
$$

中心化行列を $K_c=HKH,\ L_c=HLH$ とし、現在の実装が用いるバイアス付き有限標本推定量と正規化値は

$$
\widehat{\operatorname{HSIC}}=\frac{\operatorname{tr}(K_cL_c)}{N^2},
\qquad
A=\frac{\langle K_c,L_c\rangle_F}{\|K_c\|_F\|L_c\|_F}.
$$

帯域幅は各変数または出力の正のペア距離の中央値に基づく。正規化値は中心化カーネルの整列度であり、和が1となる分散寄与率や独立性検定のp値ではない。定数入力はゼロとして扱い、定数応答はHSICで順位付けできない。Gram行列の計算には標本数に関して二次のメモリ・時間が必要である。

PAWNとHSICは相関を含む入力標本にも適用可能だが、周辺関連の指標であるため、相関による間接的な情報寄与が現れる。また個々の入力と応答が周辺独立でも、複数入力を同時に知れば応答が決定する純粋な交互作用があり得る（例えば独立な符号変数の積）。その場合、周辺依存度だけでは交互作用を発見できない。Sobol全効果やShapley効果、複数変数を対象にする解析と使い分ける。

## GP事後感度

### 平均関数の感度と感度の事後分布

通常の感度解析は学習済みGPの平均 $m_{\mathcal D}(x)$ に対して $S_i[m_{\mathcal D}]$ を求める。しかし感度は分散の比という非線形汎関数なので、一般に

$$
S_i[E(f\mid\mathcal D)]\ne E[S_i(f)\mid\mathcal D].
$$

後者を評価するには、入力分布を固定し、事後関数 $f^{(b)}\sim p(f\mid\mathcal D)$ ごとに感度を計算する必要がある。有限点の共同事後がGaussianなら、平均ベクトル $m$ と共分散 $K$ から $f^{(b)}=m+Lz^{(b)}$（$LL^\top=K$）として一貫した経路を生成できる。各入力で独立の周辺乱数を引くと空間・時刻・設計間の共分散が消えるため、関数の感度を計算したことにならない。同じ入力点は同じ経路内で同じ応答を使う。

### 二重の標本化と誤差

各経路 $b$ について独立に無作為化した積分設計を $R$ 個用意し、一次または全効果の推定値を $\widehat S_{br}$ とする。経路ごとの平均と、積分誤差の標準誤差は

$$
\overline S_b=\frac1R\sum_r\widehat S_{br},\qquad
e_{{\rm int},b}=\frac{\operatorname{sd}_r(\widehat S_{br})}{\sqrt R}.
$$

$B$ 本の経路平均から事後平均 $\overline S=B^{-1}\sum_b\overline S_b$、経路間標準偏差 $s_{\rm post}$、経験分位点を求める。有限経路数による事後平均のMC標準誤差は、設計を固定して独立な経路を生成した条件で $s_{\rm post}/\sqrt B$ と推定できる。

ここで区間は有限積分設計上の感度の信用区間であり、経路間分散には積分誤差も残る。$R$ や $N$ を増やすことと、$B$ を増やすことは異なる誤差を減らす。事後区間の名目確率が、実世界の真の感度を繰り返し実験で含む頻度と一致する保証はない。積分設計と事後経路を別々に増やして安定性を確認する。

現行実装は全反復の共同入力点を集め、重複点を除いた後に共同事後を一括標本化する。$R N(d+2)$ 点規模の設計に対する共分散計算が必要になるため、評価点数に上限を設ける。任意の出力・モデルに対する大規模経路近似や独立チャンクの接合は行わない。

### 解析参照モデル

独立なGaussian係数 $W_1,W_2\sim\mathcal N(0,1)$ を持つランダム線形関数 $f(X)=W_1X_1+W_2X_2$ を考える。$X_1,X_2$ が独立で同じ正の分散なら、各経路で一次指標と全効果は等しく、

$$
S_1=T_1=\frac{W_1^2}{W_1^2+W_2^2}
\sim\operatorname{Beta}(1/2,1/2).
$$

これは独立な同尺度のカイ二乗変数の比から得られ、事後平均は1/2、分散は1/8となる。積分誤差と経路分布の近似精度を別々に評価する参照問題として有用である。実装ガイドの事後感度ベンチマークではこの分布との比較を行っている。

## 手法の使い分け

| 方法 | 得られる量 | 主な前提・制約 |
| --- | --- | --- |
| 局所感度 | ある設計点の変化率 | 微分可能性または有限差分、単位 |
| DGSM | 微分二乗の分布平均 | 微分可能性、尺度、スクリーニング |
| Morris | OAT有限変化の大きさ・ばらつき | 有界連続入力、格子・軌跡への依存 |
| Sobol | 一次・全効果の分散比 | 独立入力、正の有限分散 |
| Shapley | 交互作用・依存を含む分散配賦 | 条件付き標本生成、部分集合数 |
| PAWN | 出力CDFの条件付き変化 | ビン内標本数、周辺関連 |
| HSIC | 非線形な統計的関連 | カーネル・帯域幅・計算量 |
| 事後Sobol | 感度指標の事後分布 | 独立入力、共同事後経路、積分コスト |

例えば製造条件のスクリーニングにはMorris/DGSM、独立な公差要因の交互作用にはSobol、相関する条件の統計的配賦にはShapley、非対称・多峰性の出力分布にはPAWN/HSIC、観測数が少なく感度の順位に不確かさが残る場合には事後Sobolを検討する。どの方法も、指定分布や応答モデルが正しいという条件を外れて因果関係や実機での効果を証明するものではない。

## 参考文献

- Sobol, Global Sensitivity Indices for Nonlinear Mathematical Models and Their Monte Carlo Estimates, Mathematics and Computers in Simulation 55, 2001.
- Morris, Factorial Sampling Plans for Preliminary Computational Experiments, Technometrics 33, 1991.
- Sobol and Kucherenko, Derivative Based Global Sensitivity Measures and Their Link with Global Sensitivity Indices, Mathematics and Computers in Simulation 79, 2009.
- Jansen, Analysis of Variance Designs for Model Output, Computer Physics Communications 117, 1999.
- Saltelli et al., Variance Based Sensitivity Analysis of Model Output: Design and Estimator for the Total Sensitivity Index, Computer Physics Communications 181, 2010.
- Owen, Sobol Indices and Shapley Value, SIAM/ASA Journal on Uncertainty Quantification 2, 2014.
- Song, Nelson and Staum, Shapley Effects for Global Sensitivity Analysis: Theory and Computation, SIAM/ASA Journal on Uncertainty Quantification 4, 2016.
- Pianosi and Wagener, A Simple and Efficient Method for Global Sensitivity Analysis Based on Cumulative Distribution Functions, Environmental Modelling & Software 67, 2015.
- Gretton et al., Measuring Statistical Dependence with Hilbert-Schmidt Norms, ALT, 2005.
- Marrel et al., Calculations of Sobol Indices for the Gaussian Process Metamodel, Reliability Engineering & System Safety 94, 2009.
