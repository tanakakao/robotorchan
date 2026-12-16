# Physics-informed GP の基礎

物理式を既存の GP に組み込むためのコンポーネントです。専用の GP、Study、
Optimizer は必要ありません。設計上の境界は
[開発設計](../../docs-internal/architecture/physics-informed-extension.md) を参照してください。実行例は[Notebook 92](../../examples/notebooks/92_physics_informed_foundation.ipynb)にまとめています。

## 物理平均関数と残差

物理入力を u、決定論的な物理式を g(u)、未知のモデル誤差を δ(u) とすると、
f(u)=g(u)+δ(u) と表現できます。δ にゼロ平均 GP を仮定すれば、f の事前平均は
g、共分散は残差カーネルです。固定物理式の誤差やパラメータ不確実性を
自動的に積分しているわけではありません。


PhysicsMean の関数は (..., n, d) を受け取り (..., n) を返します。
単一出力、入力と同じ dtype/device が契約です。微分可能な torch 演算を使ってください。

## 物理座標とモデル座標

入力正規化 x=(u-a)/b、出力標準化 z=(y-m)/s の場合、GP 内部の平均は
(g(a+b*x)-m)/s です。AffinePhysicsCoordinates はこの逆入力変換と順出力変換だけを行い、
BoTorch の InputTransform/OutcomeTransform 自体は置き換えません。


Notebook の座標変換例では非退化の単一出力データを使用します。make_physics_transforms は学習データから固定入力範囲と Standardize の実際の統計量を取得し、対応する座標・入力変換・出力変換を一括生成します。同じ生データでモデルを構成してください。手動指定の場合は統計量の一致を利用者が確認します。データ更新時に統計量を再推定する場合は両者を
再構築してください。デフォルトの Standardize を無意識に使用しないでください。
非線形変換、部分次元の正規化、複数出力固有の変換はこの座標生成 API の対象外です。
変分 GP の fit は学習済み変換で全データをモデル座標に移してからミニバッチ化します。
変換統計量をミニバッチ単位で再推定しません。

## 物理パラメータ

PhysicalParameter は固定値または学習可能なスカラーです。有限の下限・上限を
GPyTorch の制約で表現し、事前分布は物理値上に登録します。既存の MLL 最適化は
登録された prior を利用します。これは MAP 型の点推定であり、事後分布推定ではありません。


物理式を torch.nn.Module として定義すると、パラメータとバッファはモデルに登録されます。
GPyTorch の prior を利用する場合は gpytorch.module.Module を使います。
state_dict は同じ構造を再構築して読み込みます。任意の Python 関数そのものを
state_dict が保存するわけではありません。固定パラメータはバッファとして保持されます。

## 無次元特徴量

正の物理変数 u_j と同じ単位の基準量 r_j を用いて、
各特徴を Π_j (u_j/r_j)^(a_ij) と定義できます。DimensionlessFeatures は
基準量と指数行列からこの変換を計算します。単位の自動推論や Buckingham π 群の
自動発見は行いません。物理平均の内部で使うか、前処理として利用してください。

## 外部シミュレータ

SimulatorAdapter は微分不可能な外部計算を物理座標上で点ごとに評価します。
コールバックは CPU tensor を受け取り有限なスカラーを返します。
勾配付き入力は拒否します。GP 平均関数としては使わず、シミュレータの評価データを
既存 GP やマルチフィデリティ GP に渡してください。

## 制限事項と次の段階

この基盤は単一出力・固定アフィン座標を対象とします。一般の多出力物理平均、
データ変更時の自動変換同期、未知物理パラメータの完全ベイズ推論、乗法的残差の非ガウス事後分布は
後続の設計対象です。物理知識が正しいことや外挿性能の改善を保証するものではありません。


## 逐次条件付けと混合変数

固定統計量を維持する Exact GP の condition_on_observations と fantasize は、
既存の BoTorch API を用います。条件付けは物理パラメータの再推定ではありません。
新しい学習集合で再学習する場合は座標を含むモデルを再構築します。

混合変数ではカテゴリ符号を物理式に渡す際の意味を明示します。
MixedSingleTaskGP と MixedSingleTaskVariationalGP は mean_module を直接受け取ります。
Exact GP の追加引数はキーワード専用で、既定値では従来の BoTorch 平均関数を維持します。
既存の混合カーネルとカテゴリ情報は変更しません。
カテゴリ列は連続量として正規化しないでください。

[理論](../theory/physics_informed_foundation.md)では物理平均、条件付き分布、
座標変換と物理パラメータ推定の前提を説明します。

補正モデルの構成は[残差学習ガイド](physics_discrepancy.md)を参照してください。

共分散の物理的構成は[物理カーネルガイド](physics_kernels.md)を参照してください。

## 外部確率モデル・Neural Operator

学習済み PINN、DeepONet、Fourier Operator 等の固定された関数サンプルは
`ExternalPhysicsEnsemble` で BoTorch の EnsemblePosterior に接続できます。
コールバックは `(..., q, d) -> (..., s, q, m)` を満たし、同じメンバー番号は
異なる入力点・呼び出しでも同じ関数を表す必要があります。乱数を毎回引き直したり、
候補集合に依存して予測を変えたりしないでください。学習とモデルの保存は外部で行います。

実行可能な構成例は [Notebook 92 の外部確率モデルの節](../../examples/notebooks/92_physics_informed_foundation.ipynb) を参照してください。既存の create_model に PhysicsMean と PhysicalCovarianceKernel を渡し、残差 RBF カーネルを加える構成です。

この例は単一出力・物理座標のままの入力と出力を仮定します。
外部関数の標本平均・不偏標本共分散をガウス事前分布のモーメントとして利用し、
独立な残差 GP を加えます。観測で両成分の和を条件付ける近似であり、
元の非ガウス分布を厳密に条件付けるものではありません。
外部学習に使用した観測を GP の独立な観測として重複計上しないでください。
多出力のモーメント連携は出力ごとのスカラー成分に限定されます。

直接のアンサンブル事後分布には IndexSampler とサンプルベース獲得関数を使用します。
ガウス事後分布を要求する獲得関数や fantasy は、上記の GP 構成を使います。
固定メンバーの dtype/device と入力微分可能性は利用者が管理してください。
Deep Ensemble は厳密な Bayesian PINN ではなく、簡略スペクトル演算子も
完全な FNO/PINO 実装ではありません。

比較実験はリポジトリルートから実行します。

```bash
python -m benchmarks.surrogates.physics_external --seeds 0,1,2,3,4 --n 8 --maxiter 20
```

[比較スクリプト](../../benchmarks/surrogates/physics_external.py) は同じ観測に対して
通常 GP、物理平均 GP、物理平均・共分散 GP を比較し、外挿 RMSE、MAE、
ガウス NLPD、95% 区間被覆率と幅を JSON Lines で記録します。
検証済みの [45試行の個別結果](../../benchmarks/surrogates/results/physics_external/raw.jsonl)、
[集計](../../benchmarks/surrogates/results/physics_external/summary.json)、
[出典と実験条件](../../benchmarks/surrogates/results/physics_external/manifest.json) を保存しています。
同一の真値と観測を共有する5 seedの比較であり、通常 GP は条件間で同じ結果です。

| 物理事前 | 通常 GP の RMSE | 物理平均 | 物理平均・共分散 |
| --- | ---: | ---: | ---: |
| 整合 | 0.12837 | 0.03719 | 0.05292 |
| 偏り | 0.12837 | 0.03434 | 0.05140 |
| 逆符号 | 0.12837 | 0.08356 | 0.08772 |

整合条件では平均のみの RMSE が最小ですが、95%区間の被覆率は18.3%、
ガウス NLPD は10.088です。共分散の追加により被覆率は51.4%、
NLPD は0.164へ改善する一方、通常 GP の被覆率52.3%と同程度であり、
95%の較正は達成していません。逆符号条件では両物理 GP の被覆率が100%ですが、
区間幅は0.5191と0.5274に広がり、通常 GP の0.2233より大きくなります。
逆符号でも平均 RMSE は改善していますが、seed 3では両物理 GP が通常 GP より悪化します。
共分散追加が平均のみを RMSE で上回るとは限りません。
固定された合成関数サンプルの比較であり、実際の PINN/FNO の精度、
一般的な手法の優位性、予測区間の較正を証明する結果ではありません。
