# Mixed / Discrete：獲得関数最適化の実装ガイド

## この章の問い

整数は順序・距離があるがunordered category IDに自然な距離はない。fixed features列挙とtype-aware変異を選び分ける。

数理的な正本は[理論の対応章](../../theory/optimization/04_mixed_discrete.md)とする。本章は、そこで定義される問題の**候補の座標系、内部処理、
委譲と設計上の制限**を学ぶための日本語案内である。

## 適用条件と失敗の解釈

categorical codeを連続補間して丸める方法は人工的な順序を持ち込む。q-batchでのカテゴリ割当も個別に確認する。

## 探索領域の指定

`MixedVariableSpace` にboundsと離散変数を定義した場合、統一入口は
`optimize_acqf(acq, q=1, variable_space=space)` と記述でき、boundsの再指定は不要です。
連続変数だけなら従来通り `optimize_acqf(acq, bounds, q=1)` を使用します。
両方を指定する既存の呼び方も維持しますが、境界値・dtype・deviceが一致する必要があります。
同じ数値でも計算精度やデバイスが異なる場合は、変数空間を明示的に作り直してください。
qは明示的に指定してください。

単発の最適化では、`optimize_acqf(acq, bounds, q=1, categorical_values={2: [0, 1, 2]})`
のようにカテゴリの合法値を直接指定できます。整数は `integer_dims=(1,)` で指定します。
内部では同じMixedVariableSpaceを構築し、専用の別経路は追加しません。
再利用する場合は明示的なMixedVariableSpaceを選択し、両方式の併用はエラーにします。

探索空間とモデルの学習領域は別の契約です。モデルの訓練点からboundsやカテゴリの
合法値を暗黙に推定しません。Studyでは名前付きの探索領域が正本であり、明示的な
MixedVariableSpaceはその精度でboundsが一致する必要があります。Studyの実行座標は
CPU float64に統一します。

### 統一入口と専用Optimizerの使い分け

上記の簡易指定はスカラー獲得関数の統一入口に適用します。
専用Optimizerの追加引数や戻り値を同じ形に見せるための仲介は行いません。

| 探索目的 | 入口 | 固有の契約 |
|---|---|---|
| 通常の連続・離散・混合探索 | `optimize_acqf` | 候補とスカラー獲得関数値 |
| Mixed one-shot | `optimize_mixed_one_shot_acqf` | fantasy補助行を含む離散割当て |
| Decoupled | `optimize_acqf_decoupled` | 評価マスクと候補の同時選択 |
| 時間・候補別fidelity | `optimize_temporal_mixed_fidelity` | 行別のfidelityとマスク、費用 |
| 時間・出力別fidelity | `optimize_temporal_output_fidelity` | 出力別fidelity、展開行の制約、費用 |

専用Optimizerでは数学的な意味や返却値が異なるため、現時点では
それぞれの公開シグネチャを維持します。共通の探索領域検証は
個別の意味を変えない範囲で整理する対象です。

## Native mixed BoTorchとmixed one-shotの数学的差異

$$
\max_{c\in C}\;\max_{x_{\mathrm{continuous}}}
\alpha(x_{\mathrm{continuous}},c).
$$

固定するカテゴリ値は fixed_features_list として上流へ渡される。
名前付き optimizer="botorch" は MixedVariableSpace に離散次元があれば専用mixed backendへ分岐し、明示的な割当てがなければ合法な整数・カテゴリ値の直積を生成する。固定コンテキストを適用してから組み合わせ数を確認し、既定上限1024を超える場合はエラーとする。数式は探索方針の概念化であり、BoTorch内部の全枝刈りやq-batch処理の完全な再記述ではない。

- **native mixed**
  実装入口：backends/botorch.py::optimize_acqf_mixed_botorch
  主要な制約：fixed_features_list を受け、inter-point nonlinear constraintsを拒否

- **mixed GA**
  実装入口：dispatch.pyの optimizer="ga" と MixedVariableSpace
  主要な制約：離散次元があればmixed_genetic_algorithm.pyに分岐

- **mixed one-shot**
  実装入口：one_shot/mixed.py::optimize_mixed_one_shot_acqf
  主要な制約：fantasy補助行を含む拡張batchに行別カテゴリ割当てが必要。q=1のみ

native mixedではnonlinear candidate constraintsを使用すると、
feasibleな batch_initial_conditions またはic_generator が必要となる。inter-point nonlinear制約はValueErrorで拒否され、
q点間の制約を点単位の独立制約へ無断変換しない。候補の数値精度や全制約可行性は、委譲したという事実だけから保証できない。

通常のカテゴリIDを連続座標として補間することと、カテゴリごとの固定割当てを明示することは異なる。特にone-shotのfantasy行には別々のカテゴリ値が入り得るため、
[Batch/one-shot](08_batch_one_shot.md)の拡張batch契約を参照する。

## 固定割当てとtype-aware探索の実装境界

[backends/botorch.py](../../../src/robotorchan/optim/backends/botorch.py)の
`optimize_acqf_mixed_botorch()`は、カテゴリの固定割当てと制約を検査し、上流の`optimize_acqf_mixed()`へ渡します。
連続部分の最適化は上流が担当します。

一方、[mixed_genetic_algorithm.py][mixed-ga]は、整数・カテゴリの許容値を保つローカルの探索経路です。
共通の[MixedVariableSpace][space]が変数型を表し、
[dispatch.py](../../../src/robotorchan/optim/dispatch.py)はGAとmixed空間の組合せで
この専用経路へ分岐します。カテゴリの固定列挙と、型に応じた集団探索を区別する設計です。

[mixed-ga]: ../../../src/robotorchan/optim/backends/mixed_genetic_algorithm.py
[space]: ../../../src/robotorchan/optim/domains/variable_space.py

使用手順と結果の可視化は[対応するNotebook](../../../examples/notebooks/02_mixed_single_task_gp.ipynb)を参照してください。
