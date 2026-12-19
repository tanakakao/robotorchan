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

## 参考文献

- Sobol, Global sensitivity indices for nonlinear mathematical models, 2001.
- Morris, Factorial sampling plans for preliminary computational experiments, 1991.
- Owen, Sobol indices and Shapley value, 2014.
- Pianosi and Wagener, A simple and efficient method for global sensitivity analysis based on cumulative distribution functions, 2015.
- Gretton et al., Measuring statistical dependence with Hilbert-Schmidt norms, 2005.

