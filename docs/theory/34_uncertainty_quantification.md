# 不確実性定量化（Uncertainty Quantification）

不確実性定量化（UQ）は、入力条件、応答モデル、観測などに不確かさがあるとき、目的とする応答の分布・モーメント・分位点・規格超過確率を推定する枠組みである。平均予測の精度だけでは、製造公差や品質保証に必要な尾部の挙動を判断できない。ここでは学習済みの応答モデルまたは決定論的なシミュレータを受け取り、別途指定された入力分布の下で解析する。

[実装ガイド](../guide/34_uncertainty_quantification.md)・[Notebook 101](../../examples/notebooks/101_uncertainty_quantification.ipynb)

## 入力分布と予測分布

### 不確実性の対象

学習データを $\mathcal D$、実際に実現する入力を $X\sim p_X$、潜在的な応答関数を $f$ とする。学習後の関数には事後分布 $p(f\mid\mathcal D)$ がある。以下では入力分布を外部から与え、事後関数とは条件付き独立として扱う。

- **入力由来のばらつき（aleatoric uncertainty）：** 温度・圧力・材料組成などの公差や環境変動。公差設計や制御の変更により分布自体を変えられる場合もある。
- **モデルの不確かさ（epistemic uncertainty）：** 学習データから潜在関数をどこまで推定できたか。GPでは事後分布で表す。ただしモデル形式の誤りや固定したハイパーパラメータの不確かさが自動的に評価されるわけではない。
- **観測ノイズ：** センサ誤差や潜在応答の周りの観測変動。真の品質指標の分布を知りたい場合と、計測値の分布を知りたい場合とで扱いが異なる。

分布の指定は解析対象の定義そのものである。最適化の探索範囲が一様分布であるとは限らず、GPの訓練入力の経験分布も実運用の入力分布と一致するとは限らない。

### 全期待値・全分散の導出

潜在応答を $F=f(X)$ とし、モデルの条件付き平均・分散をそれぞれ

$$
m(x)=E[F\mid X=x,\mathcal D],\qquad
v(x)=\operatorname{Var}(F\mid X=x,\mathcal D)
$$

と定義する。$\mathcal D$ を固定し、以降は条件表記を省略する。条件付き二次モーメントは $E[F^2\mid X]=v(X)+m(X)^2$ なので、

$$
\begin{aligned}
E[F]&=E_X[m(X)],\\
E[F^2]&=E_X[v(X)+m(X)^2],\\
\operatorname{Var}(F)
&=E[F^2]-E[F]^2\\
&=\underbrace{\operatorname{Var}_X(m(X))}_{\text{入力由来}}
+\underbrace{E_X[v(X)]}_{\text{条件付き事後分散の平均}}.
\end{aligned}
$$

決定論的関数では $v(x)=0$ であり、第一項だけが残る。加法的な独立観測ノイズ $\varepsilon$ の平均が0、分散が $\sigma_\varepsilon^2(x)$ の場合、観測 $Y=F+\varepsilon$ の条件付き分散は $v(x)+\sigma_\varepsilon^2(x)$ になる。

この分解は、ランダムに一つの入力を選んだときの応答の周辺分散である。積分値 $I(f)=\int f(x)p_X(x)\,dx$ 自体の事後分散とは異なる。事後共分散を $k_{\mathcal D}(x,x')$ とすると、

$$
\operatorname{Var}_{f\mid\mathcal D}(I(f))
=\iint k_{\mathcal D}(x,x')p_X(x)p_X(x')\,dx\,dx'.
$$

離散積分点の重みを $w$、共同事後共分散を $K$ とすれば $w^\top K w$ となる。例えば時系列の任意時刻の周辺分散と、時間平均の不確かさは同じではない。後者には異なる時刻間の相関が必要である（[理論36](36_uq_active_learning_robust_bo.md)）。

### 予測分位点

条件付き分布が Gaussian の場合、入力分布を積分したCDFは

$$
G(t)=E_X\left[\Phi\left(\frac{t-m(X)}{\sqrt{v(X)}}\right)\right]
$$

である。ただし $v(X)=0$ の点では $\mathbf 1\{m(X)\le t\}$ を用いる。一般にこれは Gaussian の混合であり、平均と分散が分かっても正規分布になるとは限らない。$\beta$ 分位点は $Q_\beta=\inf\{t:G(t)\ge\beta\}$ と定義し、重み付きCDFを数値的に反転できる。

決定論的なシナリオ応答の分位点は経験CDFから求められる。等重み標本の補間分位点と、重み付き経験CDFの逆関数では有限標本の規約が異なる。予測分位点は単一の周辺応答の分位点であり、軌道全体の最大値・寿命・同時保証区間ではない。

## 数値積分

UQの基礎は $J=E_X[h(X)]$ の計算である。$h$ は応答、二乗応答、条件付き分散、閾値超過の指示関数などである。

### Monte Carlo（MC）

独立同分布標本 $X^{(1)},\ldots,X^{(N)}$ を生成する。

$$
\widehat J=\frac1N\sum_{j=1}^N h(X^{(j)}),\qquad
\operatorname{Var}(\widehat J)=\frac{\operatorname{Var}(h(X))}{N}.
$$

有限分散の下では標準誤差は $s_h/\sqrt N$ で推定できる。標準誤差を半分にするには原則4倍の評価が必要である。物理次元への依存はこの収束率に直接現れないが、応答の分散、尾部事象の頻度、モデル評価費用は問題によって大きく異なる。

### Quasi-Monte Carlo（QMC）

区間 $[0,1]^d$ の低食い違い点列（Sobol列など）を用い、点の偏りや空隙を抑えながら積分する。独立な周辺分布なら各座標に逆CDFを適用し、相関正規入力なら $LL^\top=\Sigma$ を満たす Cholesky 因子を用いて

$$
X=\mu+LZ,\qquad Z\sim\mathcal N(0,I)
$$

へ写像する。MCも同じ変換で標本を生成できる。

有界変動など一定の正則性を満たす単位立方体上の積分では、Koksma–Hlawka不等式が誤差を被積分関数の変動と点集合の食い違い度で抑える。ただし逆正規CDFによる端点付近の挙動や不連続な故障指示関数には、その条件がそのまま成立するとは限らない。QMCが常にMCより正確になるという保証ではない。

スクランブル付きQMCでは異なる独立スクランブルを用いた反復 $R$ 回の積分値から、反復平均の標準誤差を推定できる。一つのQMC設計の各点を独立標本とみなした $s_h/\sqrt N$ は正当化されない。確率伝播ではMC/QMCを選べるが、後述の二値MC信頼区間をQMCへ転用しない。

### Gaussian quadrature（ガウス求積）

確率測度 $\nu$ に対する1次元積分を

$$
\int h(z)\,d\nu(z)\approx \sum_{j=1}^{n}w_jh(z_j),
\qquad \sum_j w_j=1
$$

で近似する。$n$ 点のガウス則は対応する確率測度に関し次数 $2n-1$ 以下の多項式に対して丸め誤差を除き厳密である。

正規直交多項式 $p_j$ の3項漸化式を

$$
z p_j(z)=b_{j+1}p_{j+1}(z)+a_jp_j(z)+b_jp_{j-1}(z)
$$

と書くと、$a_j$ を対角、$b_j$ を隣接非対角成分とする Jacobi 行列が得られる。Golub–Welsch法ではその固有値を求積点、各単位固有ベクトルの第1成分の二乗を確率正規化した重みとする。

- 標準正規分布（確率論的Hermite）：$a_j=0,\ b_j=\sqrt j$。
- $[-1,1]$ 上の一様分布（Legendre）：$a_j=0,\ b_j=j/\sqrt{4j^2-1}$。

独立参照座標では1次元則をテンソル積にし、重みの積で多次元積分を行う。独立一様・正規入力は尺度と位置を写像し、相関正規入力は Cholesky 写像を用いる。各次元に $n$ 点を置くと $n^d$ 点が必要となるため、低次元の滑らかな応答に適する。

平均が厳密でも分散まで厳密とは限らない。次数 $r$ の多項式応答の二乗は次数 $2r$ なので、各参照座標の次数を考慮して二次モーメントも積分できる次数が必要である。不連続な閾値、急峻な非線形、多変数ではMC/QMCと照合する。

### 多項式カオス展開（Polynomial Chaos Expansion; PCE）

参照変数 $Z$ の独立な確率測度に対する正規直交多項式の積を $\Psi_{\boldsymbol\alpha}(Z)$ とする。多重指数 $\boldsymbol\alpha=(\alpha_1,\ldots,\alpha_d)$ は各変数の多項式次数である。全次数 $r$ 以下で切り詰めると

$$
\begin{aligned}
h_r(Z)&=\sum_{|\boldsymbol\alpha|\le r}
c_{\boldsymbol\alpha}\Psi_{\boldsymbol\alpha}(Z),\\
E[\Psi_{\boldsymbol\alpha}\Psi_{\boldsymbol\beta}]
&=\delta_{\boldsymbol\alpha\boldsymbol\beta},\\
c_{\boldsymbol\alpha}&=E[h(Z)\Psi_{\boldsymbol\alpha}(Z)].
\end{aligned}
$$

最後の式は、二乗誤差 $E[(h-h_r)^2]$ を最小にする直交射影から得られる。係数の積分をガウス求積の重み付き和で近似する。定数基底を $\Psi_{\boldsymbol0}=1$ とすると直交性より

$$
E[h_r]=c_{\boldsymbol0},\qquad
\operatorname{Var}(h_r)=\sum_{\boldsymbol\alpha\ne\boldsymbol0}
c_{\boldsymbol\alpha}^2.
$$

$h$ が二乗可積分で厳密射影できる場合、残差は採用した基底に直交し、応答分散は展開内の分散と残差分散に分解される。数値射影では求積誤差も残るため、この等式を真の応答に対する厳密な誤差保証とはみなさない。求積点上での残差二乗平均が小さくても、未知の入力点での精度を保証しない。

全次数制限の基底数は $\binom{d+r}{r}$ で増える。PCEは構築費用を払った後に高速に応答を評価でき、同じ分布内で反復的に統計量を求める場面に向く。現在の展開は決定論的応答またはGP事後平均を対象とする。GP事後関数の不確かさは含まず、相関正規入力の係数は白色化座標に対するもので、元の入力の寄与率ではない。

### RBF-GPの解析的モーメント

入力が Gaussian、学習済みGPが一定平均 $m_0$、RBF共分散、独立な一定観測ノイズの場合、一部の積分は閉形式で求まる。訓練点を $t_i$、カーネル振幅を $a>0$、長さ尺度の二乗の対角行列を $\Lambda$ とする。

$$
\begin{aligned}
k(x,t)&=a\exp\left[-\tfrac12(x-t)^\top\Lambda^{-1}(x-t)\right],\\
C&=K_{TT}+\sigma_n^2 I,\qquad
\alpha=C^{-1}(y-m_0\mathbf1),\\
m(x)&=m_0+k_x^\top\alpha,\qquad
v(x)=a-k_x^\top C^{-1}k_x.
\end{aligned}
$$

ここで $k_x$ は訓練点とのカーネルベクトルであり、$X\sim\mathcal N(\mu,\Sigma)$ とする。Gaussian密度とRBFの指数を平方完成すると

$$
B(t;\Lambda)=
E_X\left[e^{-\frac12(X-t)^\top\Lambda^{-1}(X-t)}\right]
=\frac{|\Lambda|^{1/2}}{|\Sigma+\Lambda|^{1/2}}
e^{-\frac12(t-\mu)^\top(\Sigma+\Lambda)^{-1}(t-\mu)}.
$$

一次および二次のカーネル期待値を $q_i=E[k(X,t_i)]$、$Q_{ij}=E[k(X,t_i)k(X,t_j)]$ と置く。二つのRBF積を中点周りで平方完成すれば

$$
\begin{aligned}
q_i&=aB(t_i;\Lambda),\\
Q_{ij}&=a^2 e^{-\frac14(t_i-t_j)^\top\Lambda^{-1}(t_i-t_j)}
B\left(\frac{t_i+t_j}{2};\frac{\Lambda}{2}\right).
\end{aligned}
$$

したがって全期待値・全分散は

$$
\begin{aligned}
\mu_F&=m_0+q^\top\alpha,\\
V_{\rm input}&=\alpha^\top Q\alpha-(q^\top\alpha)^2,\\
V_{\rm conditional}&=a-\operatorname{tr}(C^{-1}Q),\\
V_F&=V_{\rm input}+V_{\rm conditional}.
\end{aligned}
$$

観測値を対象にするときは $V_{\rm conditional}$ に $\sigma_n^2$ を加える。この閉形式はモーメントの計算であって、周辺予測分布全体が正規であることを意味しない。行列の明示的な逆を作る必要はなく Cholesky 分解と線形方程式によって評価できる。訓練点間の $Q$ を構成するため大規模訓練集合にはコストが高い。現在の解析実装は入力・出力変換なしの native SingleTaskGP（スカラーexact RBF-GP）、一定またはゼロ平均、Gaussian入力などの条件を明示的に満たす場合に使用し、その他のモデルは一般の数値積分を選ぶ。

## 閾値リスク

### 故障確率と信頼性

上側故障確率を $p=P(F>c)$、信頼性を $1-p$ と定義する。下側規格の場合は $P(F<c)$ とする。潜在関数を一つ固定して評価するなら

$$
p(f)=\int\mathbf1\{f(x)>c\}p_X(x)\,dx.
$$

GP事後平均だけの超過確率 $p(m)$、未知関数の事後平均リスク $E_{f\mid\mathcal D}[p(f)]$、関数ごとのリスクの事後分布は区別する。Gaussian 周辺事後の場合、

$$
E_{f\mid\mathcal D}[p(f)]=
E_X\left[\Phi\left(\frac{m(X)-c}{\sqrt{v(X)}}\right)\right].
$$

分散がゼロの点では厳密な指示関数を用いる。条件付き確率を積分する方法は、各入力で応答を別途乱数生成するより二値化に伴う分散を取り除ける（全分散の法則）。この推定量の標準誤差は入力積分の誤差であり、$p(f)$ 自体の事後標準偏差ではない。

### 希少事象と重要度サンプリング

独立MCの二値イベントの標準誤差は $\sqrt{p(1-p)/N}$ であり、相対標準誤差は $\sqrt{(1-p)/(Np)}$ となる。$Np$ が小さい場合、イベントを一度も観測しない確率 $(1-p)^N$ が高い。例えば標準正規変数の4を超える確率は約 $3.17\times10^{-5}$ であり、4096標本でゼロ件となる確率は約88%である。

重要度サンプリングでは対象密度 $r(x)$ の代わりに提案密度 $q(x)$ から標本を生成する。$q$ は少なくとも $r(x)h(x)\ne0$ の領域を覆う必要がある。$h$ を故障指示関数または条件付き故障確率とすると、

$$
\begin{aligned}
p&=\int h(x)r(x)\,dx
=E_q[h(X)w(X)],\qquad w(x)=\frac{r(x)}{q(x)},\\
\widehat p_{\rm IS}&=\frac1N\sum_j h(X^{(j)})w(X^{(j)}),\\
\operatorname{Var}(\widehat p_{\rm IS})
&=\frac{E_q[(hw)^2]-p^2}{N}.
\end{aligned}
$$

適切な提案は故障領域を多く評価して分散を抑える一方、不適切な提案は極端な重みを発生させて推定精度を悪化させる。台の条件だけでは有限分散は保証されない。通常の（自己正規化しない）重要度推定量は理論上不偏だが、重みが大きい有限標本では推定値が1を超えることもある。

全重みに対する有効標本サイズの診断は

$$
N_{\rm eff}=\frac{(\sum_j w_j)^2}{\sum_j w_j^2}
$$

である。これは重みの集中度を示すが、故障イベントに固有の精度や信頼区間の被覆を保証しない。現在の実装はGaussian対象・提案を受け取り、提案の自動最適化や多峰性故障領域への専用探索を行わない。

## 推定量と誤差の区別

### モーメント推定量

入力シナリオの正規化重みを $w_j$ として

$$
\widehat\mu=\sum_j w_jm(x_j),\qquad
\widehat V_{\rm input}=\sum_j w_j(m(x_j)-\widehat\mu)^2,\qquad
\widehat V_{\rm conditional}=\sum_j w_jv(x_j).
$$

等重み $w_j=1/N$ の第一の分散は経験分布の分散であり、分母 $N-1$ を取る不偏標本分散とは異なる。明示的重み付きシナリオは積分則や指定経験分布の評価であり、希少事象推定の尤度比による非正規化重みとは区別する。

### 信頼区間

独立MCの二値イベント数を $k$、標本数を $N$、標準正規分位点を $z=\Phi^{-1}(1-\alpha/2)$ とする。Wilson区間は近似的なスコア検定 $|k/N-p|\le z\sqrt{p(1-p)/N}$ を $p$ について解いて得られる。中心・半幅は

$$
a=\frac{k/N+z^2/(2N)}{1+z^2/N},\qquad
b=\frac{z\sqrt{(k/N)(1-k/N)/N+z^2/(4N^2)}}{1+z^2/N}.
$$

区間は $[a-b,a+b]$ で、$k=0$ でも上限は $z^2/(N+z^2)$ となる。ゼロ件は故障確率ゼロの証明ではない。Wilson区間は離散性を持つ有限標本で名目被覆率を常に厳密に満たす区間ではない。

連続的な条件付き確率や重要度推定では、標本値 $h(X^{(j)})w(X^{(j)})$ の分散を用いた漸近正規近似を使う。希少イベント、重みの偏り、非有限分散では近似が信頼できない。現在の実装は正のイベント値が全くない場合などには情報の乏しい区間 $[0,1]$ を返す。いずれも、指定した入力分布と応答モデルの下での数値的な推定区間であり、実設備における未知の故障確率の保証ではない。

### 手法の選択

| 手法 | 主な対象 | 主な誤差・制約 |
| --- | --- | --- |
| MC | 一般的な入力積分・閾値イベント | 標本誤差、希少イベントの少なさ |
| QMC | 滑らかなモーメント積分 | 有効次元、反復設計、正則性 |
| ガウス求積 | 低次元の滑らかな応答 | 積分次数、点数の指数増加 |
| PCE | 反復利用する近似応答 | 展開次数、射影・求積誤差 |
| 解析的GP積分 | Gaussian入力・特定RBF-GP | モデル・分布の成立条件、行列計算 |
| 重要度サンプリング | 希少事象の確率 | 提案の適切さと重みの集中 |

入力分布の推定誤差、モデルの外挿・構造誤差、数値積分誤差は別途評価する。積分点数だけを増やしても、誤ったモデルや分布から正しい品質評価は得られない。

## 手計算例：温度・圧力の公差

独立な正規化偏差 $X_1,X_2\sim U[-1,1]$ とし、合成品質応答を

$$
f(X)=1+0.4X_1+0.2X_2^2
$$

とする。$E[X_i]=0,\ E[X_i^2]=1/3,\ E[X_i^4]=1/5$ より

$$
E[f]=1+\frac{0.2}{3},\qquad
\operatorname{Var}(f)=\frac{0.4^2}{3}
+0.2^2\left(\frac15-\frac19\right)\approx0.05689.
$$

温度の公差のみ半分の $U[-0.5,0.5]$ にすると第一の分散項は1/4になり、全分散は約0.01689になる。平均は不変である。次数2のPCEは応答を表現でき、各次元3点以上のガウス則で二乗応答まで積分できる。

規格超過率については分散だけで判断せず、閾値イベントを別途積分する。Notebook 101ではこの例を求積・PCE・独立MCで計算する。これは合成応答であり、実際には公差費用、非線形性、温度と圧力の相関、計測・モデルの校正が必要である。

## 参考文献

- Owen, Monte Carlo Theory, Methods and Examples, 2013.
- Golub and Welsch, Calculation of Gauss Quadrature Rules, Mathematics of Computation 23, 1969.
- Xiu and Karniadakis, The Wiener–Askey Polynomial Chaos for Stochastic Differential Equations, SIAM Journal on Scientific Computing 24, 2002.
- Girard et al., Gaussian Process Priors with Uncertain Inputs — Application to Multiple-Step Ahead Time Series Forecasting, NeurIPS 15, 2002.
- Rasmussen and Williams, Gaussian Processes for Machine Learning, 2006.
- Wilson, Probable Inference, the Law of Succession, and Statistical Inference, 1927.
