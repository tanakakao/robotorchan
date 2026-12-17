# 混合変数の探索空間

`MixedVariableSpace` は公開された元の候補座標で変数の意味を定義します。surrogate のカテゴリカーネル、候補制約、数値最適化 backend とは別の層です。

各次元の型は一つだけです。

- 構造化 metadata にない次元は連続値。
- `integer_dims` は `ceil(lower) .. floor(upper)` の全整数。
- `categorical_values` は明示的な有限・順序なし集合。

型の重複、範囲外の次元、合法整数のない bounds、空・重複カテゴリ、非有限値、bounds 外のカテゴリを拒否します。

```python
space = MixedVariableSpace(
    bounds,
    integer_dims=(1,),
    categorical_values={2: (0.0, 1.0, 2.0)},
)
```


## 一度だけ混合最適化する場合

モデルのカテゴリ列と、最適化時の合法な値の集合は別の情報です。
例えば学習データの第3列が材料の種類を表す場合、モデルは
`MixedSingleTaskGP(train_X, train_Y, cat_dims=[2])` を直接利用できます。
獲得関数を構築済みであれば、探索側で MixedVariableSpace を作ることは必須ではありません。

```python
from robotorchan.optim import optimize_acqf

candidates, score = optimize_acqf(
    acquisition,
    bounds,
    q=1,
    categorical_values={2: [0.0, 1.0, 2.0]},
    optimizer="botorch",
)
```

整数列があれば `integer_dims=[1]` も指定できます。整数はカテゴリとは異なります。
bounds は各合法値を含み、モデルが学習する座標系と一致させます。
繰り返し同じ探索空間を使うなら、上の MixedVariableSpace を再利用できます。

```python
candidates, score = optimize_acqf(acquisition, q=1, variable_space=space)
```

この場合 bounds の再指定は不要です。明示するなら両者が一致する必要があります。
直接指定と variable_space は同時に渡せません。
BoTorch の列挙経路には組合せ数上限（既定1024）があり、大規模な離散空間では
問題構造と対応する backend を確認してください。
Study の型付き探索空間では、既定モデルとカテゴリ列を自動選択するため、
毎回これらを手動指定する必要はありません。

## q-batch の意味

metadata は平坦化した q-batch 座標ではなく公開特徴次元ごとに定義します。q > 1 では各候補行に同じ変数の意味を適用します。点間の関係は `CandidateConstraints` が担います。

## Fixed features

`validate_fixed_features` は同じ元座標で固定値を検証します。整数固定値は整数、カテゴリ固定値は宣言集合の要素である必要があり、不正な固定値を backend が暗黙に修復することを防ぎます。

## 責務の境界

この契約は合法な値を定め、探索手法は定めません。カテゴリ変異や構造化次元の扱いは backend の capability と runtime 検証に従います。対応状況は [DE](differential-evolution.md) など各 backend の説明を参照してください。

名前付き `optimizer="botorch"` では `variable_space` の離散次元から `fixed_features_list` を自動導出できます。明示した割当ては優先されます。直接の mixed backend や専用 Strategy の引数契約は維持します。`MixedSpaceStrategy` は BoTorch による列挙経路です。共通の変数空間から backend 固有表現を導出・検証する場合も、BoTorch の制約の意味を変えません。

## Studyでの型付き探索空間

Studyでは名前と型をまとめて定義できます。

```python
from robotorchan.study import Categorical, Continuous, Integer, SearchSpace, create_study

space = SearchSpace(
    {
        "x": Continuous(0, 1),
        "count": Integer(1, 4),
        "material": Categorical([0, 2, 5]),
    }
)
study = create_study(search_space=space, optimizer="botorch")
```

カテゴリが存在する場合は既定の MixedSingleTaskGP と cat_dims が導出されます。整数のみの場合は SingleTaskGP を使用します。明示モデルは優先し、特殊モデルの固有引数は利用者が設定します。従来の上下限タプルと明示 MixedVariableSpace も利用可能です。型付き定義と明示した変数空間が矛盾する場合はエラーになります。カテゴリは有限な数値コードのみで、文字列や単一水準の型付き変数は未対応です。

実行例は [Study Notebook](../../examples/notebooks/46_study_ask_tell_mixed_q_batch.ipynb) を参照してください。
