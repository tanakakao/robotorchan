# Contributing to robotorchan

robotorchanへの貢献を歓迎します。

## 開発環境

Python 3.11以上を使用してください。
仮想環境とCPU版PyTorchの準備は[インストール手順](docs/getting_started/installation.md)を参照してください。
既にチェックアウトがある場合は、そのディレクトリを利用してください。

```bash
git clone https://github.com/tanakakao/robotorchan.git
cd robotorchan
python -m pip install -e ".[dev,examples]"
```

Fully Bayesianモデルを変更する場合は、必要に応じて次も導入してください。

```bash
python -m pip install -e ".[dev,examples,fully-bayesian]"
```

## 変更方針

- BoTorch-nativeな挙動とacquisition function互換性を維持してください。
- BoTorchに対応するモデル・likelihood・acquisition・utilityが存在する場合は、
  独自再実装よりBoTorchのwrapperを優先してください。BoTorchに対応実装がない、または
  BoTorchの契約では必要な統計的意味を表現できない場合は、独自実装を検討してください。
  その場合は既存BoTorch APIへの無理なalias・monkey patch・意味の異なる流用を避け、
  独自実装が必要な理由と統計的契約を設計文書・テストで明示してください。
- 共通wrapperではraw training dataと共通インターフェースの一貫性を維持してください。
- API変更時に旧名alias、deprecated wrapper、互換関数を追加して残さないでください。
  呼び出し側、テスト、example、Notebook、ドキュメントを新仕様へ完全に移行してください。
- 公開モデルを追加・変更した場合は、モデルガイド、理論ドキュメント、Notebookの対応範囲も確認してください。
  `models.__all__` とpublic model contract testも同じ変更で同期してください。
  ドキュメント対応情報は `MODEL_REGISTRY` を正とし、`docs/model_coverage.json` を手編集せず、
  `python scripts/generate_model_coverage.py` で再生成してください。生成物を更新し忘れないよう、
  CIでも再生成結果とcommit済みファイルの一致を検証します。
- 新しいCI jobは、既存CIでは検証できない明確な理由がある場合だけ追加してください。
- GitHub APIや自動編集で複数行コードを書き換えた場合は、更新後の実ファイルを再取得し、
  エスケープ文字（特にリテラルの `\\n`）がコードへ混入していないことを確認してください。
  改行を含む置換では `\\n` を文字列として挿入せず、必ず実改行を使用してください。
- Pythonコードは100文字の行長制限を前提に編集してください。長いtuple、関数呼び出し、条件式、
  パス文字列を追加・変更した場合は、push前に100文字超過がないことを確認してください。
- 内部helperやprivate symbolを移動・削除する場合も、リポジトリ全体の参照を検索し、
  import元・派生モデル・テストを同じ変更で新しい実装へ完全移行してください。
- Pythonコードを変更した場合は、PR作成・更新前に `ruff check .` と
  `ruff format --check .` の両方を確認してください。行長だけでなくRuff formatterの
  自動整形結果を正とし、手動整形との差分を残さないでください。
- 制約付き探索のテストデータは、固定値を手書きして実行時の制約判定へ依存させず、
  対象strategyのfeasible samplerなどで制約を満たす点を生成してください。
- 同種の失敗や修正が複数回発生した場合は、その場の修正だけで終わらせず、
  再発防止策を本ファイルの開発ルールへ追記してください。頻発する失敗をルール化すること
  自体を必須の開発手順とします。

## テスト配置

モデルテストは、capability名ではなく主たる実装責務に合わせて配置してください。
`standard`、`high_dimensional`、`robust`、`expressive`、`structured`、
`uncertain`、`preference`、`non_gp` をmodel familyとして使用します。
Mixed、MultiTask、MultiFidelity、Kroneckerなどの横断capabilityだけを理由に
新しいtop-level test familyを作成しません。

複数familyに共通するpublic API・registry・raw-data・wrapper invariantsは
`tests/models/contracts/`、acquisitionやoptimizerなどを含むcross-componentの
runtime flowは `tests/models/integration/` に配置してください。

テストを移動する場合は、commit前に `.github/workflows/` の明示的pytest path、
リポジトリ内の旧path参照、`__file__` / `Path(...).parents[...]` による
path-depth依存を検索し、移動と同じ変更で更新してください。

## 品質確認

通常の変更では、少なくとも対象範囲のテストを実行してください。

```bash
ruff check .
ruff format --check .
pytest \
  --ignore=tests/models/high_dimensional/test_fully_bayesian_single_task_gp.py \
  --ignore=tests/models/high_dimensional/test_fully_bayesian_multi_task_gp.py \
  --ignore=tests/models/high_dimensional/test_mixed_fully_bayesian.py
```

Fully Bayesian関連は専用依存関係を導入した環境で対象テストを実行してください。
Notebookを変更した場合は、リポジトリのNotebook runnerも確認してください。

## Pull Request

Pull Requestには次を簡潔に記載してください。

- 変更内容と目的
- 公開APIへの影響
- 実行したテスト
- ドキュメントやNotebookへの影響

変更は可能な限り1つの目的に絞ってください。


## ブランチの管理

- 原則として最新の main から作業ブランチを作成し、1つの目的またはPhaseを1つのPRにまとめます。
- マージ後は不要になった作業ブランチを削除します。GitHub Settings の General にある
  Automatically delete head branches の有効化を推奨します。
- 定期的に完全なcloneで次の読み取り専用監査を実行します。

```bash
python scripts/audit_remote_branches.py > branch-audit.json
```

監査はremote-tracking refを更新し、mainの祖先であるtipと要確認tipを区別します。
リモートブランチは削除しません。祖先判定だけでは削除を許可しません。
削除前にOpen PRのhead・base、保護ブランチ、進行中の作業を確認し、
対象SHAを再確認してください。Squash mergeやrebaseで祖先にならないブランチは
対応PRの統合内容を確認するまで保持します。mainは削除対象外です。

Squash merge済みのPRも監査する場合は、認証済みのGitHub CLIを使用します。

```bash
python scripts/audit_remote_branches.py --include-merged-prs > branch-audit.json
```

mainへのマージ済みPRについて、同一リポジトリのhead名・SHAが一致し、
マージコミットがmainの祖先である場合のみ `merged_pr` と分類します。
削除時にも同じ条件を再検証します。代替PRによる統合は手動確認対象です。

削除候補の確認には GitHub CLI (`gh auth login`) が必要です。まずDry-runを実行します。

```bash
python scripts/cleanup_remote_branches.py branch-audit.json
```

出力された対象を確認し、並行開発を停止した状態でのみ `--apply` を指定します。
既定では最大50件をatomic pushで削除し、SHAが変わった場合は失敗します。
出力を保存し、残件がなくなるまで再実行します。PR作成や保護設定の変更と
削除の間には競合の余地があるため、並行作業中には実行しません。

## Capability metadata

モデルや acquisition の public capability を変更した場合は、実装だけでなく registry metadata と対応する contract test も同じ変更で更新してください。モデル名の文字列解析から capability を推測する実装は追加しません。

モデル registry を変更した場合、生成物である `docs/model_coverage.json` を直接編集せず、既存の生成スクリプトを使用してください。

## 文書の配置

日本語の学習・利用文書は `docs/`、実装・保守の必須条件は `docs-internal/`、過去の監査・設計記録は `.github/project-records/` に置きます。数学的な定義・導出は Theory、固有 API・近似・テストとの対応は Guide に分けてください。

文書の追加・移動時には [分類表](docs-internal/maintenance/documentation-inventory.json) を更新し、`python scripts/check_documentation_inventory.py` と既存の文書リンク検証を実行します。ファイル名の類似だけで統合・削除せず、数式・仮定・制約・参考文献の保全を確認してください。

## Guideの責務

GuideはTheoryの数式・アルゴリズムと実際のクラス・メソッド・内部処理を対応付ける技術文書です。
BoTorch・GPyTorchへの委譲とrobotorchanの独自拡張を明示してください。
使用例はNotebook・API資料、正当性の検証はTests、監査・CI履歴は開発資料に分けます。
既存の説明を再掲せず参照し、Guideに必要なコードは実在する実装の理解に使うものへ限定します。
詳細は[文書構造の契約](docs-internal/maintenance/documentation-structure-contract.md)を参照してください。
