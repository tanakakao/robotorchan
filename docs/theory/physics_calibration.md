# Bayesian calibration と逆問題

## 問題設定

入力 \(x_i\in\mathbb R^d\)、観測 \(y_i\in\mathbb R\)、未知物理パラメータ
\(\theta\in\mathbb R^p\)、残差カーネルのパラメータ \(\eta\) を考える。
物理モデル \(g(x,\theta)\) は決定論的な応答を返すとする。
モデル構造の誤差 \(\delta\) と独立な観測誤差 \(\varepsilon_i\) を分け、

\[
y_i=g(x_i,\theta)+\delta(x_i)+\varepsilon_i,\qquad
\delta\sim\mathcal{GP}(0,k_\eta),\quad
\varepsilon_i\sim\mathcal N(0,\sigma_i^2)
\]

と仮定する。これは未知の入力や状態を推定する逆問題の一種である。
校正パラメータを調整してもモデル構造誤差がなくなるとは限らない。

## GP 残差の周辺化

\(n\) 個の観測をまとめ、\(m_\theta=(g(x_i,\theta))_{i=1}^n\)、
\(K_\eta=(k_\eta(x_i,x_j))_{ij}\)、\(D=\operatorname{diag}(\sigma_i^2)\)、
\(C=K_\eta+D\) とする。独立ガウス変数の和はガウス分布なので、

\[
p(y\mid\theta,\eta)=\mathcal N(y;m_\theta,C).
\]

対数尤度は密度の定義から

\[
\ell(\theta,\eta)=-\tfrac12 r^\top C^{-1}r
-\tfrac12\log|C|-\tfrac n2\log(2\pi),\quad r=y-m_\theta.
\]

第一項は残差の適合度、第二項は共分散による密度の正規化である。
\(C=LL^\top\) と Cholesky 分解すれば、第一項の二次形式は
\(\|L^{-1}r\|^2\)、対数行列式は \(2\sum_i\log L_{ii}\) となる。
逆行列を明示的に計算する必要はない。

## 事後分布と推論

\(z=(\theta,\eta)\) とし、同時事前密度 \(p(z)\) を指定すると

\[
p(z\mid y)=\frac{\exp(\ell(z))p(z)}
{\int\exp(\ell(u))p(u)\,du}.
\]

分母は周辺尤度で、一般に解析的には得られない。
MAP は分母が \(z\) に依存しないことを利用して
\(\hat z=\arg\max_z[\ell(z)+\log p(z)]\) を求める。
点推定であり、分布の幅や多峰性を表さない。

Laplace 近似では内部の停留点 \(\hat z\) の近傍で
対数事後密度 \(h(z)\) を Taylor 展開する。

\[
h(z)\approx h(\hat z)-\tfrac12(z-\hat z)^\top H(z-\hat z),
\qquad H=-\nabla^2 h(\hat z).
\]

一次項は停留条件により消える。\(H\) が正定値なら正規化して
\(\mathcal N(\hat z,H^{-1})\) を得る。
平坦方向・境界・複数のモードでは信頼性が低い。

Random-walk Metropolis は対称ガウス提案 \(z'=z+s\xi\)、
\(\xi\sim\mathcal N(0,I)\) に対し確率
\(\min(1,\exp(h(z')-h(z)))\) で受容する。
詳細釣り合いを満たすため適切な条件下で事後分布が定常分布になる。
ただし有限の標本は相関を持ち、提案尺度と初期値の選択に依存する。
古典的 split R-hat は分割チェーン内・間分散を比較する診断であり、
1 に近くても収束の証明にはならない。

変分推論は近似密度 \(q_\phi\) に対して

\[
\log p(y)=\mathcal L(\phi)+
D_{\mathrm{KL}}(q_\phi\|p(z\mid y)),\qquad
\mathcal L=\mathbb E_q[h(z)-\log q_\phi(z)]
\]

を利用して ELBO を最大化する。対角ガウスでは
\(z=\mu+\exp(a)\odot\xi\) と再パラメータ化できる。
相関や多峰性は対角ガウスで十分に表現できない。
正規化定数が未知の対数密度を使用した ELBO は相対値である。

## 制約と密度の座標変換

物理座標 \(\theta=T(u)\) を非制約座標 \(u\) で推論する場合、
変換が一対一かつ微分可能なら

\[
\log p_U(u)=\log p_\Theta(T(u))+\log|\det J_T(u)|.
\]

Jacobian を含まない密度は一般に異なる事後分布を与える。
MAP は密度の座標に依存するため、物理座標での MAP と
非制約座標での MAP を同一視しない。

## 識別可能性

平均応答の Jacobian \(J_{ij}=\partial g(x_i,\theta)/\partial\theta_j\)
に対し、固定 \(C\) の下で \(L^{-1}J\) を特異値分解すると、
小さい特異値に対応する右特異ベクトルが弱い感度方向を表す。
これは局所的なデータ感度であり、事前分布や共分散のパラメータ依存性を
含む完全な識別可能性診断ではない。

例えば \(g(x,\theta)=(\theta_1+\theta_2)x\) では差の方向は識別できない。
柔軟な GP 残差も物理パラメータの変化を吸収できるため、
予測精度が高くても物理パラメータが正しいとは限らない。
独立測定、実験条件の変更、物理的に根拠のある事前分布を検討する。
複数の事前分布で推論を繰り返し、推定値だけでなく信用区間や
事後予測を比較することが重要である。

## 予測と不確実性

新しい入力集合での物理平均を \(m_*\)、残差の交差共分散を \(K_{X*}\)、
新規点同士の共分散を \(K_{**}\) とする。固定 \(z\) での潜在応答は

\[
\mu_z=m_*+K_{X*}^{\top}C^{-1}r,\quad
\Sigma_z=K_{**}-K_{X*}^{\top}C^{-1}K_{X*}.
\]

パラメータの事後分布を積分した予測は一般にガウス分布ではない。
全共分散の法則から

\[
\mathbb E[Y_*]=\mathbb E_z[\mu_z],\qquad
\operatorname{Cov}(Y_*)=\mathbb E_z[\Sigma_z]+\operatorname{Cov}_z(\mu_z).
\]

第一項は条件付きの残差不確実性、第二項はパラメータ不確実性である。
新規観測の独立ノイズを予測するなら別途加える。
混合分布から標本を生成するには同一の \(z\) で全予測点を同時に
サンプリングする。各点で別々の \(z\) を選ぶと依存構造が失われる。

## 意思決定との関係

校正済み物理平均を通常の GP に渡して BO や分散ベース AL を行える。
ただし点推定を固定した GP はパラメータ不確実性を伝播しない。
完全な混合予測を意思決定に利用するには、それを保持する posterior
インターフェースと獲得関数の適合性を確認する必要がある。
応答分散の削減とパラメータ情報量の最大化は異なる目的である。

## 参考文献

- Kennedy, M. C. and O'Hagan, A. (2001). Bayesian calibration of computer models.
  Journal of the Royal Statistical Society: Series B, 63(3), 425–464.
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning.
- Gelman, A. et al. (2013). Bayesian Data Analysis, third edition.

実装の対応と制限は[利用ガイド](../guide/physics_calibration.md)を参照する。
