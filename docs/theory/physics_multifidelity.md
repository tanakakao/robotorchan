# 物理知識を用いたマルチフィデリティ GP

## 問題設定と誤差の分離

設計条件を \(x\in\mathbb R^d\)、忠実度を \(s\)、目標忠実度を \(s_\star\) とする。
忠実度は数値解析のメッシュ解像度、物理近似の精度、実験条件などを表す。
観測モデルを

\[
y(x,s)=g(x,s;\theta)+\delta(x,s)+\varepsilon(x,s)
\]

とする。\(g\) は物理モデル、\(\delta\) は構造誤差、\(\varepsilon\) は
独立観測ノイズである。費用 \(c(x,s)>0\) は誤差とは別に定義する。
高忠実度であっても観測ノイズや構造誤差が消えるとは限らない。

## 忠実度依存バイアス

既知の収束形状を利用する一例は

\[
m(x,s)=g(x,s)+(s_\star-s)^p b(x,s),\qquad p\in\mathbb N_{>0}.
\]

有限な \(b\) に対して追加バイアスは目標でゼロになる。
これは追加項に課す仮定であり、\(g\) の正確さを保証しない。
メッシュ幅 \(h\) に比例する離散化誤差なら \(h^p\) を直接使うなど、
忠実度の符号化を物理的な誤差則と整合させる必要がある。

## 離散忠実度の線形自己回帰

順序付き忠実度 \(i=0,\ldots,L-1\) に対し、独立なゼロ平均 GP
\(u_j\sim\mathcal{GP}(0,k_j)\) を用いて残差を

\[
r_0(x)=u_0(x),\qquad r_i(x)=\rho_i(x)r_{i-1}(x)+u_i(x)
\]

と定義する。全応答は \(f_i=m_i+r_i\) である。
再帰式を展開すると

\[
a_{ij}(x)=\begin{cases}0&i<j\\
1&i=j\\ \prod_{h=j+1}^i\rho_h(x)&i>j\end{cases},
\qquad r_i(x)=\sum_j a_{ij}(x)u_j(x).
\]

独立性から異なる \(u_j\) 間の交差項は消え、

\[
K((x,i),(x',l))=\sum_j a_{ij}(x)a_{lj}(x')k_j(x,x')
\]

を得る。任意の有限入力に対し \(K=\sum_j D_jK_jD_j\)、
\(D_j=\operatorname{diag}(a_{ij}(x))\) なので、
任意のベクトル \(v\) に対し
\(v^\top Kv=\sum_j(D_jv)^\top K_j(D_jv)\ge0\) が成立する。
負の伝播係数も許される。係数が入力の非線形関数でも、
決定論的に固定されている限り応答は条件付きで GP である。
伝播係数と残差分散の識別には複数忠実度の観測が必要である。

## 確率的な非線形自己回帰

低忠実度の確率変数自体を非線形に変換するモデルは

\[
f_i(x)=G_i(x,f_{i-1}(x))
\]

と書ける。\(G_i\) は拡張入力上の GP とする。
下位出力の平均だけを代入すると非線形性による平均の変化や
不確実性を失う。例えば \(\mathbb E[Z^2]=(\mathbb E Z)^2+
\operatorname{Var}(Z)\) である。
独立に学習した段階の事後分布を仮定し、同時予測点集合 \(X\) で

\[
z_0^{(m)}\sim p_0(f_0(X)\mid D_0),\quad
z_i^{(m)}\sim p_i(G_i(X,z_{i-1}^{(m)})\mid D_i)
\]

と順次サンプリングする。各段階で点間共分散を保持する。
最終標本は一般に非ガウス混合分布の近似である。
標本平均、分散、分位点は経験分布から評価できる。
独立段階の学習は、未知の下位学習入力を積分する完全ベイズの
同時学習とは異なる。下位観測を高位の学習特徴に用いる際は
利用可能性とノイズを明示する。

## 校正と目標忠実度の意思決定

固定された階層共分散と物理パラメータを含む平均に対し、
[Bayesian calibration](physics_calibration.md) の周辺尤度をそのまま利用できる。
共分散も未知なら明示的な推論座標で依存性を定義する。

目標忠実度で最大化する場合、現在の推薦値
\(V(D)=\max_x\mathbb E[f(x,s_\star)\mid D]\) とすると、
費用当たりの期待知識価値は概念的に

\[
\alpha_{\rm KG}(x,s)=
\frac{\mathbb E_{y\mid D,x,s}[V(D\cup\{(x,s,y)\})]-V(D)}{c(x,s)}
\]

である。実際の cost utility は負の改善等の扱いが異なり得る。
EI は目標忠実度を固定した候補の改善を評価し、低忠実度の情報価値を直接評価しない。
ガウス型 EPIG では候補と目標点の相互情報を
\(-\tfrac12\log(1-\rho^2)\) と評価し、目標点集合で平均する。
費用で除した EPIG は情報量／費用の貪欲な方策であって、
有限予算の大域最適方策ではない。

## 参考文献

- Kennedy and O'Hagan (2000), Predicting the output from a complex computer code
  when fast approximations are available, Biometrika 87(1), 1–13.
- Perdikaris et al. (2017), Nonlinear information fusion algorithms for data-efficient
  multi-fidelity modelling, Proceedings of the Royal Society A, 473, 20160751.
- [利用ガイド](../guide/physics_multifidelity.md)
