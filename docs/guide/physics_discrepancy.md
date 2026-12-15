# Gray-box GP と残差学習の実装ガイド

[理論](../theory/physics_discrepancy.md)と[Notebook 93](../../examples/notebooks/93_physics_discrepancy.ipynb)を併読してください。
既存の SingleTaskGP、PhysicsMean、PhysicalParameter を組み合わせます。

| 構成 | API | 意味 |
| --- | --- | --- |
| 加法 | PhysicsMean + 通常カーネル | 物理平均と加法残差 |
| アフィン | AffinePhysicalLaw + PhysicsMean | 定数・入力依存の決定論的補正 |
| 乗法 | ModulatedResidualKernel | 決定論的物理量で残差共分散を変調 |
| 確率的物理予測 | PhysicalCovarianceKernel + 残差カーネル | 独立なガウス過程の共分散和 |

AffinePhysicalLaw の scale と offset はスカラー、PhysicalParameter、または
物理入力を受けて (..., n) を返す関数です。学習可能な関数は Module に登録します。
補正は物理単位で行い、PhysicsMean がモデル単位への変換を担当します。

ModulatedResidualKernel は無次元残差のカーネルと物理単位の重みを受け取ります。
重みは符号付きでも構いません。重みがゼロの点では残差分散もゼロです。
物理出力の標準偏差で重みを割るため、座標は平均関数と整合させます。
この実装は共分散を密行列にするため、大規模近似への適用は別途評価が必要です。

PhysicalCovarianceKernel は物理座標の2入力を受けるコールバックを使用します。
diag=False では (..., n, m)、diag=True では (..., n) の共分散を返します。
入力と同じ dtype/device を維持し、対称性と半正定値性はコールバック側の契約です。
独立な残差との和は通常のカーネル加算を使います。相関付き物理予測は独立和で
置き換えてはいけません。


## 共有潜在過程と確率的な乗法補正

SharedLatentResidualKernel は物理側と残差側の負荷関数 a,b と共通カーネルを受け取り、
(a+b)h の共分散を構成します。独立残差は別の通常カーネルとして加えます。
物理単位の負荷を出力スケールで割ります。符号付き負荷で正・負の相関を表現します。
任意の交差共分散を受け取る API ではなく、共有潜在過程による構造化されたモデルです。
合成応答の事後分布を扱い、個別成分の事後同定を自動で行うものではありません。

independent_product_moments は独立な確率ベクトル G と Δ の G(1+Δ) に対する
厳密な平均・共分散を計算します。これをガウス事後分布として扱うことは近似です。
multiply_correction_samples は同時入力点を含むペアのサンプルを変換します。
依存する成分では同じ同時分布から抽出したペアを渡します。両 API は予測分布の
合成であり、積を観測した場合の非ガウス尤度による学習や条件付けは行いません。

## モデル互換性と物理式の誤指定

固定座標の変調カーネルは通常の SingleTaskVariationalGP にも渡せます。
混合変数では MixedSingleTaskGP の平均関数でアフィン補正を使用できます。
カーネル全体を変調する場合は既存の混合共分散生成関数と SingleTaskGP を組み合わせます。
後者はネイティブ MixedSingleTaskGP のカテゴリ管理契約とは区別します。
モデル単体の state_dict の再構築では、物理関数の構造も利用者が一致させます。

物理式が近似的に正しい場合、係数が偏る場合、真の傾向と逆方向の場合を
[比較スクリプト](../../benchmarks/surrogates/physics_discrepancy.py)で評価します。
同一の観測点とノイズを用い、補間・外挿の RMSE、MAE、潜在真値の NLPD、
95%区間被覆率・区間幅を記録します。乗法残差はゼロ近傍で過小な不確実性を
与える可能性があり、物理知識が誤っているときの優位性は保証されません。

## 積観測からの変分学習

product_expected_log_likelihood は独立な変分周辺分布を仮定し、
観測 y=G(1+Δ)+ε のガウス観測尤度の期待値を解析計算します。
潜在応答の積をガウス化せず、既存の SingleTaskVariationalGP を2つ組み合わせ、
各 variational_strategy の KL と合わせて最適化できます。
Notebook 93 に全バッチの学習例があります。入力・出力は共通の物理単位、
残差は無次元とし、観測ノイズ分散を既知とします。
積観測後の真の事後依存性を平均場近似は再現しません。
一般的な自動 fit、Fantasize、獲得関数への直接接続はこの目的関数の対応範囲外です。

## 物理知識を利用したベイズ最適化

物理平均を持つ既存 SingleTaskGP の posterior は通常の BO と同じ契約を持つ。
単目的最大化では LogExpectedImprovement などをそのまま使い、
best_f は物理予測ではなく観測された実験目的値から構成する。
確定的な物理制約は optimize_acqf の nonlinear_inequality_constraints
または線形制約に渡す。非線形不等式は実行可能側で非負とし、
BoTorch backend では実行可能な初期点を用意する。
制約に不確実性がある場合は確定的な候補制約と区別し、
観測モデルの事後分布から実行可能性を評価する。
物理モデルが不正確な場合には探索を誤誘導する可能性がある。

実行例は冒頭のNotebook 93の第6節を参照する。

この例では固定物理平均、単一出力、q=1、微分可能な確定制約を使用する。
物理平均と候補制約は同じ物理座標で評価する。

複数目的では目的ごとに物理平均と残差 GP を構成し、ModelListGP と
qLogExpectedHypervolumeImprovement を組み合わせられる。目的間の事後相関は
独立モデルでは表現しない。参照点は最大化方向に揃えた目的の単位で指定する。
連続忠実度と費用考慮型 KG の接続は[物理 Multi-Fidelity ガイド](physics_multifidelity.md)を参照する。

物理係数の不確実性がガウス過程として表現でき、残差と独立なら
PhysicalCovarianceKernel と残差カーネルの和を通常の GP に渡せる。
LogEI は合成応答の潜在事後分布を利用する。物理知識の誤指定に対する
性能保証、入力摂動に対する最悪値最適化、係数の完全ベイズ推論とは区別する。

時変物理モデルは make_dynamic_gp の mean_module に渡す。
物理出力単位では outcome_transform=None とする。既定の標準化を使う場合は
平均関数を対応するモデル出力単位に合わせる。half_life を指定する経路と
make_temporal_weighted_gp は非標準化の既知観測分散を使用する。
判断時刻までに到着した観測だけで学習し、物理モデルの校正も同じ情報制約に従う。
make_dynamic_acquisition と optimize_acqf_at_time に接続し、
EI の参照点は目標時刻に揃える。詳細は[Dynamic BO ガイド](dynamic_bo.md)を参照する。


## 最適解に関する事前知識

物理平均は応答関数の事前知識であり、最適解位置や最適値の信念とは異なる。
make_pibo_acquisition は既存獲得関数と位置事前重みを合成し、
正の反復番号 iteration に応じて指数 beta / iteration を設定する。
log=True では LogEI 系と対数事前重みを組み合わせる。
線形尺度では非負の獲得関数と正の有限重みを使用する。
事前重みは候補ごとに (..., q) を返す Module とする。
バッチ集約は BoTorch の PriorGuidedAcquisitionFunction の契約に従う。
One-shot KG との合成は対象外である。

ColaBO は同時事後関数サンプルごとの最適解位置と最大値に対し、
location_log_prior と value_log_prior が返す対数重みを加算して正規化する。
有限候補では select_colabo_candidates を利用する。
候補集合全体が最適解の定義域であり、eligible は選択可能点のみを制限する。
バッチは同一サンプル集合上の共同 EI を貪欲に増加させる近似である。

連続領域では make_colabo_acquisition が Matheron 関数パスを生成し、
各パスの最大値と最大化点を近似探索する。
固定したパスと重みから共同 EI を計算し、既存 optimize_acqf に接続する。
単一出力・非バッチ GP でネイティブの関数パス生成に対応するもの、
連続ボックス領域が対象である。モデル更新後は獲得関数を再構築する。
制約付きパス最大化や Pending fantasies は未対応である。

両手法の Builder は create_acquisition に名前を指定して構築できる。
ColaBO の effective_sample_size は正規化重みの二乗和の逆数であり、
サンプル重みの集中を示す。低い値は近似の不安定性を示し得るが、
事前知識の正誤を直接判定するものではない。
全サンプルを排除する信念はエラーとする。
正しい事前知識でも有限サンプルと局所パス最適化の誤差が残り、
誤った事前知識に対する探索性能の優位性は保証しない。


## Study と再現可能な閉ループ評価

Notebook 93 の第7節では πBO と有限候補・連続空間 ColaBO を、第8節では
物理平均を持つ GP の Study による逐次最適化を実行する。
Study には既存のモデル Callable と獲得関数 Callable を渡せる。
πBO の反復番号は実験履歴から更新し、ColaBO はモデル更新ごとにパスを再生成する。
復元時は観測履歴を引き継ぐが乱数生成器の状態まで復元する契約ではない。
時変物理平均は既存の時刻付き ask/tell と組み合わせ、到着済み観測だけをモデルに渡す。
ColaBO の pending fantasies と制約付きパス最大化は未対応であり、
一般の非同期・制約付き Study への直接適用を保証しない。

### 物理知識を利用した閉ループ BO の比較結果

以下は [CI run 49417317265](https://github.com/tanakakao/robotorchan/actions/runs/49417317265)
で実行した合成問題の小規模な比較である。各条件は5シードの平均であり、
同じ初期条件と評価予算を用いる。数値は丸めて表示する。
静的 BO の評価済み最良点、高忠実度の推薦点、時変目的の各時刻の損失は
異なる指標であり、表をまたいで大小を直接比較してはならない。

#### 有限候補 BO：75試行

平均累積リグレット（小さいほど良い）。

| 物理知識 | 通常BO | 物理平均 | 不確実な物理共分散 | πBO | ColaBO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned | 0.83306 | 0.75189 | 0.76833 | 0.78784 | 0.80401 |
| Biased | 0.83306 | 0.78423 | 0.76825 | 0.81607 | 0.84963 |
| Opposite | 0.83306 | 0.88856 | 0.83103 | 0.82123 | 1.16731 |

最終単純リグレットは Opposite の πBO（0.00075849）以外はすべて平均ゼロ。
逆方向の知識で物理平均や ColaBO の累積損失が増えたことに注意する。
不確実な物理共分散は独立共分散和による表現であり、最悪値最適化の保証ではない。

#### 連続空間 ColaBO：30試行

平均単純リグレット。

| 位置事前信念 | 通常BO | 中立パス近似 | ColaBO |
| --- | ---: | ---: | ---: |
| Aligned | 0.00040524 | 0.00039573 | 0.00033397 |
| Opposite | 0.00040524 | 0.00039573 | 0.00979593 |

中立パス近似を対照にして事前信念の効果とパス近似の影響を区別する。
3追加評価、16パスの初期検証である。誤った信念で単純リグレットが悪化した。

#### 費用考慮型 MFBO：20試行

平均高忠実度推薦リグレットと平均追加費用。

| 物理知識 | 通常MF-KG | Physical MF-KG | 通常費用 | Physical費用 |
| --- | ---: | ---: | ---: | ---: |
| Aligned | 0.00750 | 0.00125 | 9.4 | 10.0 |
| Opposite | 0.00750 | 0.00000 | 9.4 | 10.0 |

費用上限は10、忠実度は0.25と1.0、個別費用は2と5。
有限候補と4ファンタジーによる評価で、費用上限は共通でも実費は異なる。
この結果だけで費用効率の優位性や物理知識の誤指定に対する頑健性は証明できない。

#### Dynamic PIBO：60試行

平均 Dynamic Regret（各時刻の損失の平均）。

| 遅延 | 通常BO | Aligned | Biased | Opposite |
| --- | ---: | ---: | ---: | ---: |
| 0.0 | 0.20007 | 0.01815 | 0.02760 | 0.13233 |
| 0.3 | 0.23719 | 0.00832 | 0.02866 | 0.13609 |

8判断時刻の有限候補比較である。逆方向の物理知識では遅延なしの
最終時刻リグレットが通常BOの0.20274に対して0.40261に悪化しており、
平均指標だけで追従性能を判断しない。
時変の目的関数では過去の最大値ではなく各判断時刻の最適値を基準とする。

### 再現と適用範囲

評価モジュールは以下の通り。各 report はコマンドライン実行に対応する。
実行条件は CI ワークフローの対応するジョブを参照する。

| 評価 | 実装 | 集計 |
| --- | --- | --- |
| 有限候補 BO | [physical_bo](../../src/robotorchan/benchmarks/physical_bo.py) | [report](../../src/robotorchan/benchmarks/physical_bo_report.py) |
| 連続 ColaBO | [continuous_colabo](../../src/robotorchan/benchmarks/continuous_colabo.py) | [report](../../src/robotorchan/benchmarks/continuous_colabo_report.py) |
| MFBO | [physical_mfbo](../../src/robotorchan/benchmarks/physical_mfbo.py) | [report](../../src/robotorchan/benchmarks/physical_mfbo_report.py) |
| Dynamic BO | [physical_dynamic_bo](../../src/robotorchan/benchmarks/physical_dynamic_bo.py) | [report](../../src/robotorchan/benchmarks/physical_dynamic_bo_report.py) |

[CI workflow](../../.github/workflows/ci.yml) は生データ、集計、実行コミット、
依存ライブラリ情報を Artifact に保存する。上記4評価の合計185試行は
機能の閉ループ検証と初期性能比較であり、実データ、大規模探索、
ハイパーパラメータ学習の影響、統計的有意性、一般的な性能保証は別途検証する。
