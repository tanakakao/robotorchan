# 感度分析

## 局所感度とDGSM

局所感度は偏微分 $\partial f/\partial x_i$ であり、DGSMはその二乗の入力分布に関する期待値である。単位に依存し、正規化された寄与率ではない。

## 分散分解

独立入力のとき、一次Sobol指標は $S_i=Var(E[Y\mid X_i])/Var(Y)$、全効果は $T_i=1-Var(E[Y\mid X_{-i}])/Var(Y)$ である。全効果は交互作用を含む。分散ゼロでは定義できない。Pick-freeze法は独立な入力行列の一部を交換して条件付き分散を推定する。

Morris法は一変数ずつ変化させた有限差分の平均、絶対値平均、標準偏差を調べる。非線形性と交互作用を区別する厳密な分散分解ではない。

## 依存入力と分布ベースの指標

Shapley効果は集合 S の価値 $v(S)=Var(E[Y\mid X_S])/Var(Y)$ の限界寄与を全順序で平均する。依存による寄与も含み、因果効果とは異なる。

PAWNは条件付き出力CDFと周辺CDFのKolmogorov–Smirnov距離を集約する。HSICは入力・出力の中心化カーネル行列の内積で統計的依存を測る。カーネルと帯域幅に依存する。

## GP事後感度

潜在関数の同時事後標本ごとに感度を計算すると、感度指標自体の事後分布が得られる。独立な周辺標本を連結すると共分散を失う。有限積分設計の誤差と事後不確実性は別物である。

## Pick-freeze推定量

独立入力行列 A, B の各行を同じ入力分布から生成し、$C_i$ は A の第 i 列だけを B の対応列で置き換えた行列とする。応答を $a_j, b_j, c_{ij}$ とし、A/B応答を合わせた平均を m、分散を V とすると、中心化一次推定量とJansen全効果推定量は

$$
\hat S_i=\frac{\sum_j(b_j-m)(c_{ij}-a_j)}{NV},
\qquad
\hat T_i=\frac{\sum_j(c_{ij}-a_j)^2}{2NV}.
$$

N は各行列の行数であり、d 次元で評価回数は N(d+2) となる。有限標本では一次推定量が負になることもある。GP事後感度では各共同関数標本について同じ計算を行う。

## 参考文献

- Sobol, Global sensitivity indices for nonlinear mathematical models, 2001.
- Morris, Factorial sampling plans for preliminary computational experiments, 1991.
- Owen, Sobol indices and Shapley value, 2014.
- Pianosi and Wagener, A simple and efficient method for global sensitivity analysis based on cumulative distribution functions, 2015.
- Gretton et al., Measuring statistical dependence with Hilbert-Schmidt norms, 2005.

