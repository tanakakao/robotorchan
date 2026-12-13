# Physical data assimilation

Let the state at time $t_i$ be $x_i$, with transition $g_i$ and observation
map $h_i$. The discrete model is

$$
x_i=g_i(x_{i-1})+w_i,\qquad y_i=h_i(x_i)+v_i.
$$

The independent zero-mean Gaussian noises have covariances $Q_i$ and $R$.
The initial Gaussian prior is defined at the first observation time.

The extended Kalman filter (EKF) approximates the predicted moments by
evaluating the transition at the previous filtered mean $m$ and linearizing
with its Jacobian $A$:

$$
m^-=g_i(m),\qquad P^-=APA^T+Q_i.
$$

With observation Jacobian $H$ evaluated at $m^-$, the innovation covariance
is $S=HP^-H^T+R$ and the gain is $K=P^-H^TS^{-1}$.
The updated mean and Joseph covariance are

$$
m^+=m^-+K(y_i-h_i(m^-)),\qquad
P^+=(I-KH)P^-(I-KH)^T+KRK^T.
$$

Missing sensor components are omitted from the innovation, Jacobian and
noise covariance. A fully missing row performs prediction only.

## Joint state and parameter estimation

Augment the state with physical parameters and specify their prior
covariance, transition and process noise explicitly. A static parameter
has an identity transition and zero process noise. Its cross-covariance
with measured states enables learning from measurements. This does not
guarantee identifiability: weak excitation or confounded parameters
can prevent reliable estimation.

## 適用限界

線形ガウスモデルでは更新は厳密であるが、非線形モデルでは局所近似となる。
平滑化は未来の観測を利用するため、逐次予測の評価とは区別する。
強い非線形性や多峰性には粒子フィルタなどが必要になる。
連続時間の拡散強度と離散時間のプロセス雑音共分散は区別する。


## 変分データ同化

背景状態の平均を $x_b$、共分散を $B$ とする。
観測窓内の観測誤差は時刻間で独立なガウス分布に従うと仮定する。
観測残差を $r_i=y_i-h_i(x_i)$ とすると、強拘束4D-Varの目的関数は

$$
J(x_0)=\frac12(x_0-x_b)^TB^{-1}(x_0-x_b)
+\frac12\sum_{i=0}^{T}r_i^TR_i^{-1}r_i
$$

となる。状態軌道は $x_i=g_i(x_{i-1})$ に従い、初期状態だけを推定する。
単一時刻の場合は3D-Varとなる。

モデル誤差を許容する弱拘束4D-Varでは全状態を推定し、
独立なガウス過程雑音の仮定のもとで次の項を追加する。

$$
\frac12\sum_{i=1}^{T}
(x_i-g_i(x_{i-1}))^T Q_i^{-1}(x_i-g_i(x_{i-1})).
$$

これは状態軌道の事後密度の最大化に対応する。
線形ガウスモデルでは事後平均と一致するが、非線形の場合は局所最適解に
とどまる可能性があり、事後分散を直接与えるものではない。
窓内の将来観測も利用するため逐次フィルタとは区別する。

## 微分を用いないガウス近似

Cubature方式では状態次元を $d$、共分散の平方根を $L$ とし、
平均の周囲に $\pm\sqrt{d}L_{:j}$ の変位を持つ $2d$ 点を配置する。
等重みで非線形写像後の平均と共分散を近似する。
Ensemble Kalman Filterでは確率的な状態サンプルから標本共分散を求め、
観測との交差共分散によって各サンプルを更新する。
有限アンサンブルの標本誤差や非ガウス性によって精度は低下し得る。


## 逐次残差学習とドメイン適応

物理モデルを $g_d(x)$、設備や環境の識別子を $d$ とする。
共通残差 $\delta_s$ と設備固有残差 $\delta_d$ を互いに独立な
ガウス過程と仮定すると、観測モデルは

$$
y_d(x)=g_d(x)+\delta_s(x)+\delta_d(x)+\varepsilon
$$

であり、残差の共分散は

$$
k((x,d),(x',d'))=k_s(x,x')+\mathbf{1}_{d=d'}k_d(x,x')
$$

となる。異なる設備間では共通成分だけが相関を持つ。
新しい観測に対する残差の事後分布は通常のガウス条件付けで更新できる。
観測前の予測で評価する場合は、当該観測を条件付けに含めてはならない。
物理モデルとカーネルのパラメータを固定した条件付けは、
それらの推定不確実性を含まない。

状態推定値から残差を構成する場合、状態推定誤差は入力誤差と
出力誤差の両方に現れ、連続する時刻の残差間にも相関を生じ得る。
推定状態を真値として扱う方法は近似であり、観測雑音と状態推定誤差の
二重計上や同一観測の重複利用を避ける必要がある。
設備間の共通成分が誤指定されると負の転移が起こり得るため、
対象設備のみで学習する基準モデルとの比較が重要である。
