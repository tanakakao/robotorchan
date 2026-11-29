# 2. Gaussian Process

この章では、観測点間の共分散を使って未知の関数を推論する方法を学びます。正規分布から GP の事前分布、観測による条件付け、予測、ハイパーパラメータの学習へ順に進みます。必要な前提はベクトル・行列の積と共分散の意味です。条件付き正規分布の公式は、2.6 節で残差を分解して説明します。

## 2.1 Gaussian Process の前に：確率分布から考える

Gaussian Process（GP）を理解するには、まず「予測値を1つ返す」のではなく、
**予測値に確率分布を持たせる**という考え方が重要です。

例えば材料強度について「120 MPa」とだけ予測するモデルでは、その予測に
どれほど自信があるかは直接分かりません。確率分布として予測すれば、
「120 MPa付近がもっともありそうだが、その周辺にも可能性がある」と表現できます。

### 2.1.1 正規分布

1つの実数値 $`z`$ が正規分布に従うことを

$$
z \sim \mathcal{N}(\mu, \sigma^2)
$$

と書きます。$`\mu`$ は平均、$`\sigma^2`$ は分散です。
平均は「中心がどこか」、分散は「どの程度ばらつくか」を表します。

### 2.1.2 多変量正規分布

複数の値をまとめたベクトルについては、

$$
\mathbf{z} = [z_1, \ldots, z_n]^T
$$

$$
\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)
$$

と書けます。$`\boldsymbol{\mu}`$ は平均ベクトル、$`\Sigma`$ は共分散行列です。
共分散行列の対角成分は各値の分散、非対角成分は異なる値どうしの関係を表します。

GPでは、1点ずつ独立に予測するのではなく、この**複数点間の相関を含む分布**
を扱うことが重要です。

## 2.2 Gaussian Process とは

Gaussian Process（GP）は、**未知の関数に対する確率分布を表すベイズ的モデル**です。
より厳密には、任意の有限個の入力点を選んだとき、その点における関数値が
多変量正規分布に従うような確率過程を Gaussian Process と呼びます。

通常の回帰では、例えば

$$
y = w^T x + b
$$

のように有限個のパラメータ $`w`$, $`b`$ を学習します。

一方、GPでは未知関数 $`f(x)`$ に対して

$$
f(x) \sim \mathcal{GP}(m(x), k(x,x'))
$$

という事前分布を仮定します。

ここで

- $`m(x)`$ は平均関数
- $`k(x,x')`$ は共分散関数（kernel）

です。

GPの重要な特徴は、任意の有限個の入力点

$$
X = \{x_1,\ldots,x_n\}
$$

における関数値ベクトル

$$
\mathbf{f} = [f(x_1),\ldots,f(x_n)]^T
$$

が多変量正規分布に従うことです。

$$
\mathbf{f} \sim \mathcal{N}(\mathbf{m}, K)
$$

ここで

$$
\mathbf{m}_i = m(x_i)
$$

$$
K_{ij} = k(x_i,x_j)
$$

です。

## 2.3 GPを直感的に理解する

GPでは「近い入力点では似た関数値を取りやすい」といった仮定を kernel によって表現します。

例えば、温度が 500 ℃ と 501 ℃ の条件では、目的特性も似る可能性が高いと考えます。

このとき、入力点同士の類似度を

$$
k(x,x')
$$

で表します。

類似度が大きい点では、関数値も強く相関すると仮定します。

つまり GP は、

```text
入力空間の近さ・類似性
        ↓
Kernel
        ↓
関数値同士の共分散
        ↓
未観測点の予測分布
```

という構造になっています。

## 2.4 観測ノイズ

実験値や測定値にはノイズが含まれることがあります。

一般に

$$
y_i = f(x_i) + \epsilon_i
$$

とし、

$$
\epsilon_i \sim \mathcal{N}(0,\sigma_n^2)
$$

と仮定します。

このとき観測値 $`y`$ の共分散行列は

$$
K_y = K + \sigma_n^2 I
$$

となります。

ここで $`I`$ は $`n \times n`$ の単位行列です。ノイズは観測ごとに独立で、潜在関数とも独立と仮定しています。したがって、関数値の共分散にノイズ分散を対角成分として加えます。測定ごとの分散が既知で異なる場合は、$`\sigma_n^2 I`$ をその分散を並べた対角行列に置き換えます。

ノイズを入れることで、すべての観測点を完全に補間するのではなく、観測誤差を許容した回帰ができます。

## 2.5 事前分布と事後分布

GPでは、データを見る前には未知関数に対して事前分布を持ちます。

$$
f \sim \mathcal{GP}(m,k)
$$

観測データ

$$
\mathcal{D}=\{X,y\}
$$

を得ると、ベイズ則により関数の分布を更新します。

更新後の分布を posterior（事後分布）と呼びます。概念的には Bayes 則

$$
p(f \mid \mathcal{D}) \propto p(\mathcal{D} \mid f) p(f)
$$

によって、prior $`p(f)`$ と likelihood $`p(\mathcal{D}\mid f)`$ を組み合わせ、
posterior $`p(f\mid\mathcal{D})`$ を得ます。

BOでは、この posterior の予測平均だけでなく予測不確実性も使って、
次の候補点を選択します。

## 2.6 予測分布の導出

学習入力を $`X`$、予測したい点を $`x_*`$ とします。ここでは学習点数を $`n`$、入力次元を $`d`$ とし、$`X`$ を各行が入力点である $`n \times d`$ 行列として扱います。観測ベクトル $`y`$ と平均ベクトル $`m(X)`$ は長さ $`n`$ です。

以下では平均関数・kernel・ノイズのハイパーパラメータを固定します。$`K_y=K+\sigma_n^2I`$ が正定値で可逆であることを仮定します。正の独立ノイズは、半正定値の kernel 行列に対してこの条件を与えます。

学習点における観測値と、予測点における未知関数値の同時分布は

$$
\begin{bmatrix}
y\\f_*
\end{bmatrix}
\sim
\mathcal{N}
\left(
\begin{bmatrix}
m(X)\\m(x_*)
\end{bmatrix},
\begin{bmatrix}
K + \sigma_n^2 I & k_*\\
k_*^T & k_{**}
\end{bmatrix}
\right)
$$

と書けます。

ここで

$$
k_* =
\begin{bmatrix}
k(x_1,x_*)\\
\vdots\\
k(x_n,x_*)
\end{bmatrix}
$$

$$
k_{**}=k(x_*,x_*)
$$

です。

学習点と予測点は別々の分布ではなく、kernel による相関を含む
**1つの同時正規分布**として表されています。観測値 $`y`$ が得られたという条件を
付けて予測点の分布を求める操作を conditioning（条件付け）と呼びます。

### 相関する部分と独立な残差に分ける

公式を得るため、中心化した観測から説明できる部分と残りを分けます。次の残差を考えます。

$$
r=f_*-m(x_*)-k_*^T K_y^{-1}(y-m(X)).
$$

このとき、観測との共分散は

$$
\operatorname{Cov}(r,y)
=k_*^T-k_*^T K_y^{-1}K_y=0
$$

です。$`r`$ と $`y`$ は同時正規な変数の線形変換なので、無相関であることから独立です。観測 $`y`$ を固定しても残差の分布は変わらず、平均は 0、分散は

$$
\operatorname{Var}(r)=k_{**}-k_*^T K_y^{-1}k_*
$$

になります。したがって、観測から説明される線形項が条件付き平均、独立な残差の分散が条件付き分散です。この引き算は block 共分散行列の Schur complement にも対応します。

多変量正規分布の条件付き分布から、posterior mean は

$$
\mu(x_*)
=
m(x_*)
+
k_*^T(K+\sigma_n^2I)^{-1}(y-m(X))
$$

となります。

posterior variance は

$$
\sigma^2(x_*)
=
k_{**}
-
k_*^T(K+\sigma_n^2I)^{-1}k_*
$$

です。

平均の式では、観測値と prior mean の差 $`y-m(X)`$ が、学習点と予測点の
共分散を通して予測へ反映されます。分散の式では、prior variance $`k_{**}`$ から
観測によって減少した不確実性を差し引いています。

数式には $`(K+\sigma_n^2I)^{-1}`$ が現れますが、実装では通常、
逆行列を明示的に作らず Cholesky 分解などを用いて線形方程式を解きます。

平均関数を 0 とすれば

$$
\mu(x_*) = k_*^T(K+\sigma_n^2I)^{-1}y
$$

と簡略化できます。

### 複数の予測点をまとめて扱う

予測入力を $`X_*`$ の $`q`$ 行にまとめると、$`K_{*X}`$ は $`q\times n`$、$`K_{X*}=K_{*X}^T`$ は $`n\times q`$、$`K_{**}`$ は $`q\times q`$ です。平均と共分散は

$$
\mu_*=m(X_*)+K_{*X}K_y^{-1}(y-m(X)),
\qquad
\Sigma_*=K_{**}-K_{*X}K_y^{-1}K_{X*}.
$$

となります。$`\Sigma_*`$ の対角は各点の予測分散、非対角は予測点間に残る依存です。各点の平均・分散が同じでも、非対角が異なれば「複数点のどれかが良い値を取る」確率は変わります。複数候補を同時に選ぶ場面では、この joint distribution を保つことが重要です。

## 2.7 予測平均の意味

posterior mean

$$
\mu(x_*)
$$

は、既知の観測値を kernel による類似度で重み付けした予測と解釈できます。

予測点 $`x_*`$ と強く相関する観測点ほど、その予測に大きく影響します。

そのため、kernel の設計は予測形状に直接影響します。

### 観測が 1 点だけの場合

平均 0 の GP で、観測点と予測点の事前分散をともに 1、点間共分散を 0.8 とします。観測ノイズ分散が 1、観測値が 2 なら、$`K_y=2`$ なので

$$
\mu_*=\frac{0.8}{2}\,2=0.8,
\qquad
\sigma_*^2=1-\frac{0.8^2}{2}=0.68.
$$

です。観測値 2 をそのまま予測せず、事前平均 0 から 0.8 だけ修正します。ノイズの大きい観測を弱く信頼するためです。同じ条件で将来の観測を予測する分散は、さらにノイズ分散 1 を加えた 1.68 になります。

## 2.8 予測分散の意味

posterior variance

$$
\sigma^2(x_*)
$$

は「その点についてモデルがどれだけ不確かか」を表します。

近い点ほど強く相関する kernel では、観測点の近くで不確実性が小さくなりやすくなります。ただし、距離だけで決まる一般則ではなく、kernel、ノイズ、観測配置に依存します。

ここで $`\sigma^2(x_*)`$ は、潜在的な関数値 $`f(x_*)`$ の posterior variance です。
将来のノイズ付き観測を

$$
y_* = f(x_*) + \epsilon_*
$$

とすると、独立な Gaussian noise のもとでは

$$
\operatorname{Var}(y_* \mid \mathcal{D})
=
\operatorname{Var}(f_* \mid \mathcal{D}) + \sigma_n^2
$$

となります。**関数そのものの不確実性と測定ノイズは別のもの**です。

また、Gaussian likelihood と固定された hyperparameter のもとでは、
posterior covariance は観測入力、kernel、noise などから決まり、
観測値 $`y`$ そのものには依存しません。posterior mean は観測値に依存します。ただし、ハイパーパラメータを観測から推定し直す場合には、それらを介して予測共分散も変わります。

この予測分散が BO にとって非常に重要です。

通常の点予測モデルでは

```text
x → y_hat
```

ですが、GPでは

```text
x → Normal(mu(x), sigma^2(x))
```

となります。

このため、

- 予測平均が高い場所
- 不確実性が高い場所

の両方を評価できます。

## 2.9 GPと補間

ノイズがほぼ 0 の Exact GP では、学習点付近で posterior variance が非常に小さくなり、観測点をほぼ補間します。

ただし実験データに測定誤差がある場合、ノイズを 0 と仮定しすぎると過学習につながる可能性があります。

そのため実務では、

- ノイズをモデルに推定させる
- 測定ごとに既知の観測分散を与える

といった扱いが重要です。

## 2.10 Hyperparameter

Kernel には lengthscale や outputscale などの hyperparameter があります。

例えば RBF kernel では

$$
k(x,x')
=
\sigma_f^2
\exp\left(
-\frac{\|x-x'\|^2}{2\ell^2}
\right)
$$

と書けます。

ここで

- $`\ell`$ : lengthscale
- $`\sigma_f^2`$ : outputscale

です。

これらは通常、データから学習します。

## 2.11 Marginal Log Likelihood

Exact GP では hyperparameter を Marginal Log Likelihood（MLL）最大化によって推定することが一般的です。

観測値 $`y`$ の周辺尤度は

$$
p(y\mid X,\theta)
=
\mathcal{N}(y; m(X), K_\theta + \sigma_n^2I)
$$

です。

潜在関数値を積分したこの分布は、Gaussian な関数値と独立 Gaussian ノイズの和から得られます。$`\theta`$ は平均・kernel・学習対象のノイズのパラメータをまとめた記号です。ここから先では $`m=m(X)`$、$`K_y=K_\theta+\sigma_n^2I`$ と略記します。

多変量正規分布の密度の指数項と正規化係数の対数を取ると、その対数は

$$
\log p(y\mid X,\theta)
=
-\frac{1}{2}(y-m)^TK_y^{-1}(y-m)
-\frac{1}{2}\log|K_y|
-\frac{n}{2}\log(2\pi)
$$

となります。

第1項は観測データへの適合を表します。第2項の $`\log|K_y|`$ は、
モデルが許す関数の広がりに関係する complexity term です。
第3項は正規分布の正規化定数です。二次形式は観測残差を共分散の尺度で測り、log determinant は分布の広がりに応じた密度の正規化を担います。両者の釣り合いによって、残差を小さく見せるため分散をむやみに大きくすることを防ぎます。log determinant 単独でモデルの複雑さを単純に順位付けできるわけではありません。

したがって周辺尤度は、単純な訓練誤差だけでなく、
**データへの適合とモデルの複雑さの両方**を考慮します。

そのため、GPは単純な誤差最小化とは異なる形で hyperparameter を学習します。パラメータに事前分布を加えた推定では、この対数尤度に対数事前分布を加えて最適化します。いずれも非凸な最適化になり得るため、得られた点推定が大域最適解であるとは限りません。

ここまでの予測式は、推定したパラメータを固定する条件付きの式です。その推定の不確実性まで積分した完全 Bayesian な予測とは異なり、データが少ない場合などには不確実性を過小評価し得ます。

## 2.12 Cholesky 分解と計算量

実装上は、

$$
(K+\sigma_n^2I)^{-1}
$$

を明示的に逆行列として計算するのではなく、通常 Cholesky 分解を用いて線形方程式を解きます。

たとえば $`K_y=LL^T`$ と分解すれば、$`Lz=y-m(X)`$ と $`L^T\alpha=z`$ を順に解き、予測平均を $`m(X_*)+K_{*X}\alpha`$ と計算できます。共分散の補正には $`V=L^{-1}K_{X*}`$ を使い、$`\Sigma_*=K_{**}-V^TV`$ とします。同じ分解は $`\log|K_y|=2\sum_i\log L_{ii}`$ にも利用できます。逆行列を保存する必要がない理由は、必要なのが逆行列そのものではなく、ベクトル・行列への作用だからです。

数値丸めで分解が不安定な場合に小さな対角項を加える処理は、計算を安定させるためのものです。測定過程を表す観測ノイズ分散とは目的が異なり、同じ意味で解釈しません。

密な $`n \times n`$ 共分散行列を直接扱う標準的な Exact GP では、
Cholesky 分解が主要な計算になります。その代表的な計算量は概ね

$$
\mathcal{O}(n^3)
$$

メモリ量は

$$
\mathcal{O}(n^2)
$$

です。

このためデータ数 $`n`$ が非常に大きくなると Exact GP は重くなります。

その場合は Variational GP などの近似手法を検討します。

## 2.13 ARD

入力次元ごとに異なる lengthscale を持たせることを Automatic Relevance Determination（ARD）と呼びます。

$$
k(x,x')
=
\sigma_f^2
\exp\left(
-\frac{1}{2}
\sum_{j=1}^d
\frac{(x_j-x'_j)^2}{\ell_j^2}
\right)
$$

各次元に対して $`\ell_j`$ を持つため、変数ごとの変化スケールを学習できます。

小さな lengthscale は、その変数方向で関数が大きく変化することを意味します。

ただし、単純に lengthscale の大小だけで因果的な変数重要度を判断すべきではありません。

## 2.14 「ノンパラメトリック」とは何か

GPはしばしば **nonparametric model** と呼ばれます。ただし、
「パラメータが存在しない」という意味ではありません。
lengthscale、outputscale、noise level などの有限個の hyperparameter は存在します。

ここでいう nonparametric は、未知関数そのものを線形回帰の係数ベクトルのような
固定個数のパラメータだけで表現する必要がなく、データが増えるにつれて
扱う関数値や共分散構造も拡張される、という意味です。

## 2.15 単一出力と複数出力の理論的な違い

単一出力 GP はスカラー値の潜在関数 \(f(x)\) に共分散
\(k(x,x')\) を置きます。複数出力の場合は出力添字 \(t\) を導入し、

$$
\operatorname{Cov}(f_t(x),f_{t'}(x'))
= k((x,t),(x',t'))
$$

という出力間の共分散も指定する必要があります。出力ごとに独立した GP を置く場合、
異なる出力間の共分散はゼロです。一方、MultiTask GP では出力間の相関を
利用して情報共有できます。詳しくは
[Multi-task / Multi-output](07_multitask_multioutput.md) を参照してください。

## 2.16 強みと適用上の限界

ここまでの予測は、選んだ平均・kernel・Gaussian 観測モデルの仮定のもとで成立します。正確な条件付けができることと、現実のデータ生成過程にその仮定が合うことは別です。

### 強み

- 少量データでも比較的使いやすい
- 不確実性を自然に得られる
- kernel を通して事前知識を組み込める
- BOとの相性が良い

### 弱み

- Exact GP はデータ数が増えると重い
- 高次元では学習が難しくなりやすい
- kernel の仮定が不適切だと性能が落ちる
- 外挿には基本的に弱い

## 2.17 非線形自己回帰GP（NAR / NARX）

### 2.17.1 時間カーネルとの違い

時間を入力するGPは $y_t=f(t)+\epsilon_t$ として周期や時間相関を表現します。
自己回帰では、過去の応答と操作・環境の履歴から次の応答を説明します。
例えば製造プロセスでは現在の温度だけでなく、過去の温度や直前の製品特性が次の応答に影響します。

応答 $y_t\in\mathbb R^p$、外生入力 $u_t\in\mathbb R^r$、ラグ集合 $L_y,L_u$ に対し

$
z_t=[(y_{t-\ell})_{\ell\in L_y},(u_{t-\ell})_{\ell\in L_u}]
\in\mathbb R^{p|L_y|+r|L_u|}
$

と定義します。ラグ0は意思決定時点で既知の応答または指定する操作です。
一歩先のスカラー応答について

$
y_{t+1}=f(z_t)+\epsilon_{t+1},\qquad f\sim\mathcal{GP}(m,k).
$

外生入力がなければNAR、含めればNARXです。有限履歴が予測に十分という仮定であり、
真の物理状態が観測されるとは限りません。潜在状態を持つ状態空間モデルとは区別します。

### 2.17.2 条件付き予測

教師データを $(z_t,y_{t+1})$ として構成すれば、既知の履歴に対する通常のGP条件付き予測を利用できます。
独立Gaussian観測ノイズを仮定し $K_y=K(Z,Z)+\sigma_n^2 I$ とすると、

$
\mu_*=m(z_*)+K(z_*,Z)K_y^{-1}(Y-m(Z)),
$

$
\Sigma_*=K(z_*,z_*)-K(z_*,Z)K_y^{-1}K(Z,z_*).
$

将来観測の分散には観測ノイズも加えます。隣接教師行は履歴を共有するため、
独立同分布の行とはみなせません。これは既知の履歴と固定ハイパーパラメータの条件付き予測であり、
初期状態・未知遷移関数・ノイズを含む自己回帰過程の全同時分布とは異なります。
測定誤差を含む応答を入力に戻す場合、入力不確実性も問題になります。

### 2.17.3 観測ステップと実経過時間

不規則観測では1観測前と10秒前は異なります。利用可能時刻を $a(s)$ とし、
意思決定時刻 $t$ における実時間ラグ $d$ を

$
s^*(t,d)=\max\{s:s\le t-d,\ a(s)\le t\}
$

で選ぶ方法があります。該当観測がない場合や $(t-d)-s^*$ が許容する古さを超える場合は欠損です。
応答と外生入力の観測時刻は独立でも構いません。教師は名目時刻 $t+h$ 以降の
指定許容幅内の最初の観測を採用する方法があります。実際のホライズンがずれるため、
評価にもその差を反映します。暗黙補間や未来値による過去の補完は行いません。

### 2.17.4 分布ラグ

長い履歴 $H_t\in\mathbb R^{L\times r}$ を固定基底 $B\in\mathbb R^{L\times b}$ で射影すると

$
Z_t=B^TH_t,\qquad Z_{t,j,c}=\sum_{\ell=1}^L B_{\ell j}H_{t,\ell c}
$

となります。$Lr$ 次元を $br$ 次元へ変換し、均等・指数減衰・遅延ピーク等を表せます。
これは線形投影の後に非線形GPを適用する構成です。基底の重みは因果効果ではありません。
基底をデータから選択・学習する場合は訓練区間内で行います。

### 2.17.5 ラグ選択とRolling Origin Validation

ラグを増やすと表現力が増す一方、共線性、欠損行の増加、高次元化が生じます。
比較には共通意思決定行・同一教師を使います。分割起点 $o_k$ とギャップ $g$ に対して、
学習行の意思決定時刻と全教師の利用可能時刻はともに $o_k-g$ より前でなければなりません。
各分割でモデルと前処理を学習し直し、例えば出力数 $p$ に対し

$
S(L)=\frac1K\sum_{k=1}^K\frac1{n_kp}
\sum_{i\in T_k}\|\hat y_i^{(L)}-y_i\|^2
$

を比較します。分割に等しい重みを与える指標です。選択に使った誤差は独立な性能評価ではないため、
未使用の外部評価区間を残します。観測済み履歴を利用する一歩先評価と自由走行予測は区別します。

### 2.17.6 多変量・多ホライズン

正のホライズン集合 $H$ に対し $(y_{t+h})_{h\in H}$ を直接予測すると出力数は $p|H|$ です。
独立出力GPでは出力間相関をモデル化しません。再帰予測では一歩先の予測を入力へ戻すため、
次の入力が確率変数となります。全分散公式より

$
\mathrm{Var}(Y_{t+2}\mid\mathcal D)
=\mathbb E[\mathrm{Var}(Y_{t+2}\mid Y_{t+1},\mathcal D)\mid\mathcal D]
+\mathrm{Var}(\mathbb E[Y_{t+2}\mid Y_{t+1},\mathcal D]\mid\mathcal D).
$

平均代入だけでは一般にこの両項を再現できません。同じ未知遷移関数の依存にも注意が必要です。
直接予測と再帰的軌跡予測を区別します。

### 2.17.7 動的意思決定

既知履歴を固定し、操作可能な現在入力だけを探索する一歩先候補選択は

$
u_t^*=\arg\max_{u\in\mathcal U}\alpha(z_t^{\mathrm{fixed}},u)
$

です。同一履歴での並列候補は逐次実行される制御軌跡とは異なります。
予測的関係は介入効果を保証せず、閉ループの交絡、入力の励起不足、
分布変化、制御の安定性と安全性を別に検証します。

## 2.18 状態空間表現によるGPと非線形GPSSM

### 2.18.1 潜在状態とは何か

観測値そのものを履歴入力とする自己回帰とは異なり、状態空間モデルでは
観測できない状態ベクトルを導入します。例えば真の温度とその変化率を状態とし、
ノイズを含む温度計の値を観測とできます。線形Gaussianの場合、

$
x_k=A_kx_{k-1}+w_k,\quad y_k=Hx_k+v_k,\quad
w_k\sim\mathcal N(0,Q_k),\quad v_k\sim\mathcal N(0,R_k)
$

とします。初期状態と各ノイズは独立と仮定します。
状態を導入すること自体はGPを意味しませんが、特定の時間カーネルのGPには
等価な有限次元の状態空間表現があります。

### 2.18.2 Matérnカーネルの厳密な表現

連続時間の線形確率微分方程式を

$
dx(t)=Fx(t)dt+L\,d\beta(t),\quad D=LL^T
$

とし、標準Brownian運動を仮定します。安定なドリフト行列と定常初期状態の下で

$
FP_\infty+P_\infty F^T+D=0
$

が成立します。時間差 $\tau\ge0$ に対し潜在関数 $f(t)=Hx(t)$ の共分散は

$
k(t+\tau,t)=H\exp(F\tau)P_\infty H^T
$

です。Matérnの平滑度 $\nu=p+1/2$ （非負整数p）ではスペクトル密度が
角周波数に対して $(\lambda^2+\omega^2)^{-(p+1)}$ に比例し、
$\lambda=\sqrt{2\nu}/\ell$ のとき伝達関数 $(s+\lambda)^{-(p+1)}$ で
表現できます。状態を関数値とその時間微分に取れば次の行列を得ます。

Matérn 1/2では $F=-\lambda,\ P_\infty=\sigma_f^2,\ D=2\lambda\sigma_f^2$ です。
Matérn 3/2では

$
F=\begin{pmatrix}0&1\\-\lambda^2&-2\lambda\end{pmatrix},
\quad P_\infty=\sigma_f^2\begin{pmatrix}1&0\\0&\lambda^2\end{pmatrix},
\quad D=4\sigma_f^2\lambda^3 e_2e_2^T.
$

Matérn 5/2では

$
F=\begin{pmatrix}0&1&0\\0&0&1\\-\lambda^3&-3\lambda^2&-3\lambda\end{pmatrix},
\quad
P_\infty=\sigma_f^2
\begin{pmatrix}
1&0&-\lambda^2/3\\
0&\lambda^2/3&0\\
-\lambda^2/3&0&\lambda^4
\end{pmatrix},
\quad D=\frac{16}{3}\sigma_f^2\lambda^5 e_3e_3^T.
$

ここで $e_j$ は第j座標の単位ベクトル、Hは第1座標を選択します。
上記は固定したパラメータと正確な算術の下で元のMatérn GPと等価です。
RBFのスペクトル密度は有理関数ではないため、同じ有限次元の厳密表現を
一般には持ちません。有限次元化には近似の選択と誤差評価が必要です。

### 2.18.3 不規則観測と離散化

観測間隔 $\Delta_k=t_k-t_{k-1}$ ごとに

$
A_k=\exp(F\Delta_k),\quad
Q_k=\int_0^{\Delta_k}\exp(Fs)D\exp(F^Ts)\,ds
=P_\infty-A_kP_\infty A_k^T
$

を用います。定常共分散の差を取る式は短時間で桁落ちし得ます。
Van Loan法は

$
\exp\left(\Delta_k\begin{pmatrix}F&D\\0&-F^T\end{pmatrix}\right)
=\begin{pmatrix}A_k&B_k\\0&A_k^{-T}\end{pmatrix},\quad Q_k=B_kA_k^T
$

を利用します。長い時間間隔では逆向きの指数が大きくなり得るので、
短時間とそれ以外の数値計算経路を使い分ける合理性があります。
時間の単位は微分状態の尺度と相関長に影響します。
状態共分散が悪条件となる極端な尺度では倍精度でも注意が必要です。

### 2.18.4 Kalman FilterとInnovation尤度

前時点の条件付き平均と共分散を $m_{k-1},P_{k-1}$ とします。
予測は

$
m_k^-=A_km_{k-1},\quad P_k^-=A_kP_{k-1}A_k^T+Q_k.
$

観測が利用可能ならInnovationとその共分散、Kalman gainを計算します。

$
e_k=y_k-Hm_k^-,\quad S_k=HP_k^-H^T+R_k,\quad
G_k=P_k^-H^TS_k^{-1}.
$

更新は $m_k=m_k^-+G_ke_k$ です。共分散はJoseph形式

$
P_k=(I-G_kH)P_k^-(I-G_kH)^T+G_kR_kG_k^T
$

で計算できます。これは正確な算術では通常の共分散更新式と等価です。
観測が欠損した場合は予測を更新結果とし、その観測の尤度項を除外します。
異分散の既知観測ノイズは各時刻の $R_k$ で与えられます。

スカラー観測の場合、Innovationによる対数周辺尤度は

$
\log p(y_{1:n}\mid\theta)
=-\frac12\sum_{k\in O}[\log(2\pi)+\log S_k+e_k^2/S_k].
$

Oは観測済みの時刻集合です。これは固定パラメータで密行列GPの周辺尤度と等価です。
最尤推定でハイパーパラメータを学習できますが、局所最適性や較正は保証されません。

### 2.18.5 RTS Smootherと同時予測

Filterは時点kまでの観測で条件付けますが、Smootherは全観測で条件付けます。
後向きgain

$
J_k=P_kA_{k+1}^T(P_{k+1}^-)^{-1}
$

によって平滑化平均・共分散を

$
m_k^s=m_k+J_k(m_{k+1}^s-m_{k+1}^-),\quad
P_k^s=P_k+J_k(P_{k+1}^s-P_{k+1}^-)J_k^T
$

と更新します。$i<j$ なら条件付き交差共分散は
$J_iJ_{i+1}\cdots J_{j-1}P_j^s$ です。
観測されていない予測時刻を同じ時間軸に追加すれば、過去と未来を含む
同時事後分布を構成できます。平滑化状態を過去時点でのオンライン特徴量に
用いると未来情報の漏洩になります。

最終フィルタ状態の時刻をTとし、全候補が $t,s\ge T$ の場合、
$A_t=\exp(F(t-T))$ とおけば

$
m(t)=HA_tm_T,\quad
k_{\mathrm{post}}(t,s)=k(t,s)-HA_t(P_\infty-P_T)A_s^TH^T.
$

ここでは中心化した潜在関数を扱います。定数平均を用いる場合は平均に戻します。
将来観測には別途観測ノイズを加えます。q-batchの獲得関数では
非対角共分散が必要であり、周辺分散だけを独立サンプル化してはいけません。
状態次元をdとすると逐次尤度計算は代表的に $O(nd^3)$、
全状態履歴の保存は $O(nd^2)$ です。最終状態のみの更新なら
履歴保存を省けますが、全候補の同時共分散を実体化すれば $O(q^2)$ の記憶を要します。

### 2.18.6 非線形GPSSMとParticle Filter

非線形の未知遷移を $x_{k+1}=f(x_k,u_k)+w_k$、観測を
$y_k=h(x_k)+v_k$ とします。fにGP事前分布を置くGPSSMでは
潜在状態と未知関数が結合し、一般に厳密なGaussian推論はできません。
同一関数fを軌跡全体で共有するため、各遷移で独立にGP周辺分布から
サンプルを取ることは元の結合GP事後分布と同じではありません。

既知状態の遷移データからGPを学習済みとし、近似的なMarkov遷移として

$
x_{k+1}\mid x_k,u_k,\mathcal D
\sim\mathcal N(\mu_f(x_k,u_k),\mathrm{diag}(v_f(x_k,u_k))+Q)
$

を使う方法があります。ここでvは潜在関数の周辺分散、Qは独立したプロセスノイズです。
出力間相関と関数共有による時刻間依存を捨てる近似であり、
未知状態と遷移関数の同時学習とは異なります。
既知状態の教師がない場合は、潜在軌跡を含む変分推論やParticle MCMCなどが必要です。

Bootstrap Particle Filterでは粒子 $x_k^{(i)}$ を遷移分布から生成し、
前の正規化重みを $\bar w_{k-1}^{(i)}$ とすると

$
w_k^{(i)}=\bar w_{k-1}^{(i)}p(y_k\mid x_k^{(i)}),\quad
\bar w_k^{(i)}=w_k^{(i)}/\sum_jw_k^{(j)}.
$

再サンプリング直後の前時点重みは等しくなります。重み付き状態平均と共分散は

$
\hat m_k=\sum_i\bar w_k^{(i)}x_k^{(i)},\quad
\hat P_k=\sum_i\bar w_k^{(i)}(x_k^{(i)}-\hat m_k)(x_k^{(i)}-\hat m_k)^T.
$

有効サンプル数 $\mathrm{ESS}=1/\sum_i(\bar w_k^{(i)})^2$ が小さい場合は
粒子を重みに従い再サンプリングします。これは重みの縮退を緩和しますが、
状態多様性の減少やモデルの誤指定を解消する保証はありません。
正規化前の重み和の対数を各時刻で加えると観測対数尤度の推定値を得ます。
対数変換後の推定量が不偏とは限りません。離散的再サンプリングを含む
通常の実装をそのまま微分可能な学習目的とみなしません。

### 2.18.7 意思決定への接続と限界

時間のみのGPの候補は観測時刻など実際に選択できる変数に限定します。
過去時刻の再計測や未来の応答の値を操作できるわけではありません。
非線形状態遷移で操作を選ぶ際、状態の点推定に条件付けたGP獲得関数は
状態不確実性を積分した最適化とは異なります。期待効用を粒子分布で積分する方法や
将来軌跡・制約を扱う制御は別の問題です。
線形GPの厳密性、非線形フィルタの近似誤差、実際の意思決定の安全性を区別します。

## 2.19 この章で覚えておくこと

最初は次の流れを押さえると、GPの全体像を見失いにくくなります。

~~~text
入力点
  ↓
kernel で点どうしの共分散を定義
  ↓
複数点の関数値に joint Gaussian prior を置く
  ↓
観測データで conditioning
  ↓
posterior mean + posterior covariance
  ↓
BO が予測値と不確実性を利用
~~~

GPの中心は単に「滑らかな曲線を引くこと」ではなく、
**入力点間の共分散構造を通じて、未知関数についての確率分布を更新すること**です。

## 2.20 次に読む章

GPの性質は kernel によって大きく決まります。

次章では、kernel が何を意味し、RBF・Matérn・ARD などが予測にどう影響するかを説明します。

→ [3. Kernel](03_kernel.md)

## 参考文献

1. Rasmussen, C. E., and Williams, C. K. I. (2006).
   *Gaussian Processes for Machine Learning*. MIT Press.
2. Williams, C. K. I., and Rasmussen, C. E. (1996).
   Gaussian processes for regression.
   *Advances in Neural Information Processing Systems 8*.
3. Rasmussen, C. E. (2004).
   Gaussian processes in machine learning.
   *Advanced Lectures on Machine Learning*, 63-71.

4. Ljung, L. (1999). *System Identification: Theory for the User*, 2nd ed. Prentice Hall.
5. Girard, A., Rasmussen, C. E., Quiñonero-Candela, J., and Murray-Smith, R. (2003).
   Gaussian process priors with uncertain inputs: application to multiple-step ahead time series forecasting.
   *Advances in Neural Information Processing Systems 15*.
6. Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review.
   *International Journal of Forecasting*, 16(4), 437–450.

7. Hartikainen, J., and Särkkä, S. (2010). Kalman filtering and smoothing solutions to temporal Gaussian process regression models.
   *IEEE International Workshop on Machine Learning for Signal Processing*. https://doi.org/10.1109/MLSP.2010.5589113
8. Van Loan, C. F. (1978). Computing integrals involving the matrix exponential.
   *IEEE Transactions on Automatic Control*, 23(3), 395–404.
9. Rauch, H. E., Tung, F., and Striebel, C. T. (1965). Maximum likelihood estimates of linear dynamic systems.
   *AIAA Journal*, 3(8), 1445–1450.
10. Gordon, N. J., Salmond, D. J., and Smith, A. F. M. (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation.
    *IEE Proceedings F*, 140(2), 107–113.
11. Frigola, R., Chen, Y., and Rasmussen, C. E. (2014). Variational Gaussian process state-space models.
    *Advances in Neural Information Processing Systems 27*.
    https://proceedings.neurips.cc/paper_files/paper/2014/file/875b60cf697a9e09e12c0f07b982e431-Paper.pdf
12. Särkkä, S., and Svensson, L. (2023). *Bayesian Filtering and Smoothing*, 2nd ed. Cambridge University Press.
