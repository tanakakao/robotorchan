# シンボリック回帰と支配方程式発見

## 1. 有限候補ライブラリによる同定

状態または設計変数を \(x\in\mathbb R^d\)、応答を \(y\in\mathbb R^m\) とする。
候補関数 \(\phi_j(x)\) を並べた行列 \(\Theta_{ij}=\phi_j(x_i)\) に対し、
\(Y=\Theta\Xi+E\) を近似する。自律型ODEの場合は \(Y=\dot X\) であり、
\(\dot x=\Xi^\top\phi(x)\) が同定対象となる。
有限候補集合に真の項が含まれる保証はない。

## 2. Sequential Thresholded Least Squares (STLSQ)

列ごとのRMS \(s_j=(n^{-1}\sum_i\Theta_{ij}^2)^{1/2}\) で正規化し、
\(Z_{ij}=\Theta_{ij}/s_j\) とする。ゼロ列は除外する。
各出力について活性集合 \(A\) 上で

\[
\min_{\beta_A}\|y-Z_A\beta_A\|_2^2+\alpha\|\beta_A\|_2^2
\]

を解き、\(|\beta_j|<\lambda\) の項を除いて再推定する。
収束または反復上限まで繰り返し、物理単位に戻した係数は
\(\Xi_j=\beta_j/s_j\) である。Ridgeは拡張行列の擬似逆によって解く。
閾値は正規化空間の係数に適用するため、応答の単位に依存する。
これは単調な支持集合縮小であり、L0最適化の大域解や真の支持集合の
復元を保証しない。相関の強い候補項やノイズによって識別性は悪化する。

## 3. 微分観測と軌道検証

不等間隔時刻の左右間隔を \(h_-,h_+\) とすると、局所二次補間の微分は

\[
\widehat{\dot x}_i=
\frac{h_+(x_i-x_{i-1})/h_-+h_-(x_{i+1}-x_i)/h_+}{h_-+h_+}.
\]

端点を除外する。中心差分は未来側の点を使うためオンライン推定ではない。
分割を先に行い、異なる軌道や時系列分割の境界を越えて差分を取らない。
微分観測または外部GP等による微分推定値も入力できるが、その不確実性は
現実装のSTLSQでは積分しない。

独立軌道について微分RMSEと初期値からの自由予測RMSEを区別する。
RK4は非剛性自律ODEの数値検証であり、刻み幅による誤差を別途確認する。
閾値選択には検証微分RMSEと活性項数のペナルティを用いる。
異なる出力単位を単純平均しない。最終評価には未使用のテスト集合を確保する。

## 4. 物理平均、残差、係数校正

選択した数式 \(g_\theta(x)=\phi_A(x)^\top\theta\) に対して
\(f(x)=g_\theta(x)+\delta(x)\)、\(\delta\sim\mathcal{GP}(0,k_\delta)\)
とする。係数固定、周辺尤度による同時最適化、Bayesian calibrationを区別する。
校正尤度は \(Y\mid\theta\sim\mathcal N(\Phi_A\theta,K_\delta+\Sigma)\)。
Gaussian prior \(\mathcal N(m_0,S_0)\) と固定共分散 \(C\) の場合、
事後精度 \(S^{-1}=S_0^{-1}+\Phi_A^\top C^{-1}\Phi_A\)、
事後平均 \(m=S(S_0^{-1}m_0+\Phi_A^\top C^{-1}Y)\) を得る。
一般の事前分布・パラメータ依存共分散には既存の
[校正手法](physics_calibration.md)を利用する。

全共分散の法則によって、条件付きGP残差共分散と係数による条件付き平均の
共分散を加える。これは選択した構造を条件とする不確実性であり、
モデル構造の事後分布ではない。GP残差が係数の誤りを吸収しうるため、
識別性と独立データでの外挿を評価する。

## 5. 意思決定と制限

固定または最適化済み係数を持つ通常のGPなら既存qLogEI、qPosteriorVariance
などに接続できる。校正混合事後分布の獲得関数積分は別問題である。
外部数式は制限付きASTからtorch演算に変換する。数式の安全性は物理的正しさ、
次元整合性、全域での微分可能性を意味しない。
汎用的な数式探索、剛性ODE、一般PDE同定、構造のベイズ平均は対象外。

参考: Brunton, Proctor & Kutz (2016), Discovering governing equations from data
by sparse identification of nonlinear dynamical systems, PNAS,
DOI: 10.1073/pnas.1517384113.
