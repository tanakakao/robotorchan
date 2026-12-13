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
