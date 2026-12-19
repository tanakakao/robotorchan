# 不確実性を目的とした能動学習とロバストBO

## 線形汎関数の能動学習

潜在GPの線形汎関数を $L=\sum_i w_i f(z_i)$ とする。候補点のノイズ付き観測を y(x) とすると、Gaussian条件付き分散の公式から

$$
Var(L\mid y(x))=Var(L)-\frac{Cov(L,y(x))^2}{Var(y(x))}.
$$

右辺の減少項を最大化することで、積分値の推定を目的とした観測点を選択できる。固定されたGPパラメータと線形汎関数を仮定する。

非線形汎関数 H は現在の平均ベクトル m の周りで $H(f)\approx H(m)+\nabla H(m)^T(f-m)$ と近似できる。平滑化した故障確率やSobol指標への適用は局所近似であり、真の非線形事後分散削減を保証しない。

## ロバスト目的と確率制約

設計 x に対して環境変数を $\xi$ とする。期待値最大化、平均から分散を引く目的、下側分位点や下側尾部平均は異なるリスク選好を表す。

確率制約 $P_\xi(g(x,\xi)>c)\leq\epsilon$ は、シナリオごとの指示関数の平均から近似できる。指示関数をlogistic関数で置き換えると勾配が得られるが、厳密な上界にはならない。

潜在関数の各事後標本についての条件付きシナリオリスクと、事後分布を積分した周辺予測リスクは異なる。独立な検証シナリオと統計的誤差評価が必要である。

## 参考文献

- Rasmussen and Williams, Gaussian Processes for Machine Learning, 2006.
- O'Hagan, Bayes-Hermite quadrature, 1991.
- Rockafellar and Uryasev, Optimization of conditional value-at-risk, 2000.

