# 時系列分類の確率的予測と意思決定

[実装ガイド](../guide/temporal_classification.md)・[Notebook 80](../../examples/notebooks/80_temporal_classification.ipynb) と対応する。回帰の確率的予測については [時系列予測](temporal_forecasting.md)、分類モデル自体の基礎については [分類](24_classification.md) を参照する。

## 1. 問題設定と情報集合

製造設備の正常・異常、材料の合否、複数の故障モード、劣化段階など、未来の応答が離散カテゴリである問題を考える。時刻 \(t\) のラベルを \(Y_t\in\{0,\ldots,C-1\}\)、予測起点 \(o\) の情報集合を \(\mathcal I_o\) とする。利用可能時刻 \(a_t\) が観測時刻 \(t\) より遅れることがあるため、学習ラベルは \(t\le o,\ a_t\le o\) の両方を満たす必要がある。観測順と到着順は異なり得る。

目的は単なるクラス判定ではなく、

$$
p(Y_{t_1},\ldots,Y_{t_H}\mid \mathcal I_o,X_*),
\quad o<t_1<\cdots<t_H
$$

の推定である。\(X_*\) は起点で既知の未来時刻、予定操作、または仮定された外生変数である。未来の実現値を既知として使用すると、実運用では再現不能な予測になる。時刻を入力にした分類と、過去ラベルを入力にした状態遷移分類は別のモデル化である。

## 2. 潜在GPと分類尤度

二値分類では潜在関数 \(f\sim GP(m,k)\) とし、probit link を使えば

$$
P(Y=1\mid f)=\Phi(f),\quad P(Y=0\mid f)=1-\Phi(f).
$$

潜在事後分布が \(N(\mu,\sigma^2)\) のとき、周辺予測確率は \(\Phi(\mu/\sqrt{1+\sigma^2})\) である。単に平均を link に通した \(\Phi(\mu)\) とは異なる。これは潜在関数の不確実性を積分した結果である。

多クラス分類ではクラスごとの潜在関数 \(f_c\) と softmax link を用いる。

$$
p_c(f)=\frac{\exp f_c}{\sum_j\exp f_j},\qquad
\bar p_c=E_{q(f\mid D)}[p_c(f)].
$$

一般に softmax と期待値は交換できない。独立なクラスGPであっても確率は総和1の制約を共有するため独立ではない。

順序分類では潜在関数 \(f\) と順序付き閾値 \(-\infty=b_0<b_1<\cdots<b_C=\infty\) に対して、

$$
P(Y=c\mid f)=\Phi(b_{c+1}-f)-\Phi(b_c-f).
$$

順序を持たない故障種別に順序尤度を使うべきではない。一方、正常・軽度・重度など順序が物理的に意味を持つ場合は、単一潜在軸と閾値による構造化が有効である。カテゴリ番号の差が実際の劣化量の差と等しいとは限らない。

## 3. 学習と時間カーネル

非Gaussian尤度のため、回帰のような厳密なGaussian事後更新は一般には成立しない。誘導変数 \(u=f(Z)\) を利用する変分GPでは

$$
\mathcal L= \sum_{i=1}^N E_{q(f_i)}[\log p(y_i\mid f_i)]
-D_{\rm KL}[q(u)\Vert p(u)]
$$

を最大化する。ミニバッチでは観測項を全データ数に対応させる。入力変換、潜在次元削減、カテゴリ符号化は学習時と予測時で一致させる。時間カーネルとして Matérn、周期、非定常 Gibbs、Spectral Mixture などが考えられる。時刻を入力に含めても、自動的に周期性や状態遷移が導入されるわけではない。モデルの仮定に応じてカーネルや遷移特徴量を選択する。

## 4. 周辺確率と同時軌跡

固定された未来入力のもとで潜在関数のサンプル \(f_*^{(b)}\sim q(f_*\mid D)\) を全時刻同時に生成し、確率 \(p_{hc}^{(b)}\) に変換する。条件付きで \(Y_h^{(b)}\sim\mathrm{Categorical}(p_h^{(b)})\) を抽選する。尤度が条件付き独立である場合でも、潜在GPを積分すると時刻間ラベルは依存する。

クラス集合 \(A\) に一度以上入る確率は

$$
P(\exists h:Y_h\in A)\approx
\frac1B\sum_{b=1}^B \mathbf1\{\exists h:Y_h^{(b)}\in A\}.
$$

固定入力の条件付き独立モデルなら、潜在確率を使う Rao–Blackwell 化として \(E_f[1-\prod_h(1-\sum_{c\in A}p_{hc}(f))]\) も可能である。周辺平均の積 \(1-\prod_h(1-\bar p_{h,A})\) は独立性の追加仮定を要求する。例えば、全時刻が同一の二値状態を共有し各時刻の異常確率が0.2なら、3時刻の期間内異常確率は0.2であり、独立仮定の0.488とは異なる。現実のイベント判定には同時軌跡を使用する。

## 5. 不確実性の分解

固定入力の分類では Shannon entropy \(H(p)=-\sum_c p_c\log p_c\) とし、

$$
I(Y;f\mid D)=H(\bar p)-E_f[H(p(f))]
$$

を潜在関数に関する認識的不確実性の指標として使える。各クラスの確率分散 \(\operatorname{Var}_f(p_c(f))\) も同様である。ラベル指示変数の分散には

$$
\operatorname{Var}(\mathbf1_{Y=c})
=E_f[p_c(1-p_c)]+\operatorname{Var}_f(p_c)
$$

という分解が成り立つ。これらは周辺時刻の診断であり、バッチ全体の相互情報量とは異なる。再帰予測やシナリオ混合の確率サンプルには履歴ラベルや外生条件の変動も混入するので、単純な分散を純粋な epistemic uncertainty と呼ばない。

## 6. 再帰分類と有限状態格子

過去ラベルのラグ集合を \(L\)、外生特徴量を \(u_k\) とし、

$$
p(Y_{k+1}\mid f,z_k),\quad
z_k=(\operatorname{encode}(Y_{k-\ell}):\ell\in L,\ u_k)
$$

という一段階遷移モデルを考える。非順序クラスには one-hot を使用する。順序クラスでも数値インデックスを使うことは等間隔性に関する仮定を加える。学習と推論で同一の符号化を使う。

ラベル数 \(C\)、ラグ数 \(L_n\)、ホライズン \(H\) なら、最大 \(H C^{L_n}\) 個の有限候補入力を列挙できる。Joint 方式は格子全体から同じ潜在事後関数に対応する確率を抽選し、各軌跡で実際に訪問した状態を参照する。同じ特徴量行は重複を除去できる。これにより適応的に決まる未来入力でも共有関数の依存を保持する。有限格子の大きさはラグ数に対して指数的であり、上限を設ける必要がある。密なGP共分散の計算も候補点数に応じて増加する。

Marginal 方式は訪問状態ごとに周辺予測確率を使用する。共有された潜在関数の不確実性を積分する順序が違い、Joint と同じ軌跡分布にはならない。単一の決定論的 argmax ラベルを再帰入力にする手法は、多峰性や遷移確率を失う。再帰方式ではラベル抽選を行い、実現し得る複数経路を保持する。

## 7. 不規則時刻と外生シナリオ

観測ステップラグは直前の行から数える。経過時間ラグは意思決定時刻 \(t\) と指定時間 \(\ell\) に対し \(t-\ell\) 以下の最新観測を使う。許容追加経過時間を超えた観測は拒否する。浮動小数点の境界近傍では表現誤差に注意し、時刻の単位と正規化を統一する。観測間隔によって状態遷移が変わるなら時間差自体を特徴量にする。

未来外生変数がシナリオ \(s\) と重み \(w_s\) を持つとき、

$$
p(Y_*\mid D)=\sum_s w_s p(Y_*\mid X_*^{(s)},D).
$$

周辺確率は重み付き平均となる。軌跡ごとにシナリオを一度選択し、全期間でそのシナリオを保持する。時刻ごとに独立抽選すると、温度上昇が数日続くなどの経路依存を破壊する。入力不確実性モデルの点ごとの積分と、時間相関を持つシナリオ分布は別の問題である。

## 8. MultiTaskと高度なモデル

タスク \(j\) と時刻 \(t\) の潜在関数に ICM を使う場合、\(k((t,j),(t',j'))=k_t(t,t')B_{jj'}\) と表せる。\(B\succeq0\) はタスク間共分散である。全時刻・全タスクをまとめて潜在事後分布へ問い合わせることで、共通の設備状態やライン間の相関を反映する。タスク軸を時刻軸として集計しない。Block-design 二値モデルの既存サンプリングAPIは時刻をバッチとして扱うため、同時軌跡が必要なら Long-format を利用する。

PCA/PLS/Random Projection は入力を低次元に写し、SAAS/MAP-SAAS は関連次元を絞る事前構造を持つ。ALEBO は埋め込み座標の Mahalanobis 計量、Joint Encoder は学習可能な特徴量変換、Deep GP は階層潜在関数を利用する。それぞれ時間情報を消失させないこと、埋め込み座標と物理座標を区別することが必要である。Multi-Fidelity は時刻とは別の忠実度軸を扱う。ロバストラベル尤度では観測ラベルの汚染と潜在真値を区別する。

非GP単体分類器の predict_proba は周辺予測であり、GP事後関数サンプルとは異なる。アンサンブルはメンバーを軌跡単位で共有する経験的分布を構成できるが、真の事後分布である保証はない。

## 9. 時系列校正

確率校正とは予測確率と実現頻度の整合性を改善することを指す。Temperature Scaling は

$$
\tilde p_c(T)=
\frac{\exp(\log p_c/T)}{\sum_j\exp(\log p_j/T)},\quad T>0
$$

であり、過信を緩和する \(T>1\) と、確率を鋭くする \(T<1\) がある。校正集合の負対数尤度を最小化する。クラス順序（argmax）は保存するが、順序分類の期待値や中央値は変わり得る。

予測起点 \(o_i\)、ホライズン \(h\) ごとに、過去に発行されかつ対象ラベルが現在までに到着した予測 \(\{j<i:a_{jh}\le o_i\}\) のみを使う。ウィンドウを制限すれば最近の分布変化へ追随できる可能性があるが、標本不足で温度推定が不安定になる。校正集合で NLL が悪化しないことは未来の NLL 改善を保証しない。周辺校正後の確率から同時軌跡の依存構造は復元できない。

## 10. Prequential 評価と適応的再学習

Prequential は予測を発行し、ラベルが到着してから誤差を計算し、必要に応じ次回予測前に更新する評価方法である。同じラベルを複数回ドリフト検出器に入力しない。現在の予測対象ラベルは学習から除外する。

予測確率 \(p\) と one-hot ラベル \(e_Y\) に対する Brier 損失 \(B=\|e_Y-p\|^2\) は、正しい条件付き分布 \(Y\sim\mathrm{Categorical}(p)\) なら \(E[B\mid p]=1-\sum_c p_c^2\) である。従って

$$
r=B-(1-\|p\|^2)
$$

は平均ゼロの診断量となる。CUSUM の両側統計量を

$$
S_t^+=\max(0,S_{t-1}^++r_t-k),\quad
S_t^-=\max(0,S_{t-1}^--r_t-k)
$$

と更新し、閾値を超えたら再学習の根拠とする。\(k\) は allowance である。残差の分散は確率に依存し、時系列依存もあるので固定閾値の誤警報率は自動では保証されない。実際の正常期間で閾値・ウィンドウ長・再学習コストを調整する。

分類では Gaussian 共役更新式を使わず、利用可能な履歴からモデルを再構築する。全履歴再学習は長期情報を維持する一方、過去分布に引きずられる。Window Refit は変化への追随を重視するが少数クラスの消失に注意する。

## 11. 評価指標

評価は共通の起点・ホライズン・ラベル集合で行う。欠損ラベルを有効件数から除く。

$$
\mathrm{NLL}=-N^{-1}\sum_i\log p_{i,y_i},\quad
\mathrm{Brier}=N^{-1}\sum_i\sum_c(p_{ic}-\mathbf1_{y_i=c})^2.
$$

NLL と Brier は proper scoring rules であり、Accuracy だけでは判別できない確率予測の品質を評価する。Brier は全クラス和を使うため二値の片側だけを使う定義の2倍となる。ECE は最大予測確率を等幅ビンへ分割し、各ビンの正解率との差の絶対値を件数加重したものである。ビン数・標本数に依存し、クラス別校正を保証しない。

順序分類には累積確率 \(F_i(c)=\sum_{j\le c}p_{ij}\) を使う Ranked Probability Score

$$
\mathrm{RPS}=N^{-1}\sum_i\sum_{c=0}^{C-2}
(F_i(c)-\mathbf1_{y_i\le c})^2
$$

を追加する。絶対順位損失に対する Bayes decision は予測中央値であり、Ordinal MAE はこれを利用する。指標が定義できない空ホライズンは NaN とし、ゼロとして扱わない。重複予測窓は独立ではないため、独立系列や seed 単位で集計する。

## 12. BO・ALへの接続

既知の将来時刻を固定して操作変数を選ぶ場合と、観測予定時刻そのものを選ぶ場合は区別する。分類制約の周辺実行可能確率は \(\sum_{c\in A}p_c(x,t)\) である。正のEIへ確率を掛ける soft weighting は有用なヒューリスティックだが、厳密な chance constraint や時刻間同時実行可能性を保証しない。q点の確率積には独立仮定がある。

AL の Predictive Entropy はラベル不確実性を、BALD は潜在関数との相互情報量を選択基準とする。バッチの周辺予測エントロピーの集約と、共同ラベル分布に基づく相互情報量は異なる。具体的な獲得関数の実装上の区別は実装ガイドを参照する。予測時刻や操作条件の候補制約、評価コスト、ラベル到着、時間経過に伴う目的変化は別途定義する。通常の獲得関数を未来の入力空間に適用することと、Dynamic BO や Temporal AL 固有の意思決定問題を解くことは同一ではない。

## 参考文献

- Rasmussen and Williams (2006), Gaussian Processes for Machine Learning, Chapters 3, 4. https://gaussianprocess.org/gpml/
- Hensman, Matthews and Ghahramani (2015), Scalable Variational Gaussian Process Classification, AISTATS.
- Chu and Ghahramani (2005), Gaussian Processes for Ordinal Regression, JMLR 6, 1019–1041.
- Guo et al. (2017), On Calibration of Modern Neural Networks, ICML.
- Gneiting and Raftery (2007), Strictly Proper Scoring Rules, Prediction, and Estimation, JASA 102, 359–378.
- Page (1954), Continuous Inspection Schemes, Biometrika 41, 100–115.
- Houlsby et al. (2011), Bayesian Active Learning for Classification and Preference Learning, arXiv:1112.5745.
- Kirsch, van Amersfoort and Gal (2019), BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning, NeurIPS.
