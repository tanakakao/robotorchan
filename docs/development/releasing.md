# リリース手順

`robotorchan` のPyPIリリースでは、`pyproject.toml` の `project.version` をバージョンの基準とします。

## バージョン規約

Semantic Versioningを基本とし、Git tag / GitHub Releaseは `v{version}` 形式にします。

例:

- package version: `0.1.0`
- Git tag: `v0.1.0`
- GitHub Release: `v0.1.0`
- PyPI version: `0.1.0`

公開workflowは、Release tagと `pyproject.toml` のversionが一致しない場合は停止します。
`pyproject.toml`、`CITATION.cff`、`CHANGELOG.md` のrelease情報も同じversionに揃えます。

## リリース前チェック

1. `main` が最新で、CIが成功していることを確認します。
2. `pyproject.toml` の `project.version` を次のversionへ更新します。
3. `CITATION.cff` の `version` も同じversionへ更新します。
4. `CHANGELOG.md` の対象versionとリリースノートを確認し、実際の公開日にリリース日を記録します。
5. version変更をPull Request経由で `main` にマージします。
6. CIのpackage jobとpackage-platform-smoke jobを確認します。必要に応じてローカルでも配布物を確認します。

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
python scripts/check_distributions.py dist pyproject.toml
```

同じwheelをLinux / WindowsのPython 3.11–3.13で検証するCIを用意しています。
Linux 3.11のpackage jobでは基本インストールに加え、tree、causal、dataframe、
ngboost、cmaes、fully-bayesianの追加依存を導入した代表機能を確認します。
SAASのwheel検証はコンストラクタまでで、NUTS推論は既存の専門CIで検証します。
各プラットフォームの実行環境・依存バージョンはCIの package-smoke artifact を確認します。
これらは軽量な動作検証であり、全OS・全依存バージョンの組合せを保証しません。

7. 最終的なドキュメント修正PRをマージした後、最新 `main` の対象commitに `v{version}` tagを作成します。古いCI検証済みcommitにタグを固定しないでください。
8. 同じtagからGitHub Releaseを公開します。
9. `Publish to PyPI` workflowの成功を確認します。
10. PyPIから通常インストールできることを確認します。

```bash
pip install robotorchan
```

## 公開workflowの安全条件

`.github/workflows/publish.yml` はGitHub Releaseの`published`イベントで起動します。
次の検証に成功した場合のみ、`pypi` environmentの公開jobへ進みます。

- GitHub Releaseのtagが `v{project.version}` と一致する
- tagのcommitが `main` に含まれる
- `CITATION.cff` のversionが `project.version` と一致する
- sdist / wheelのbuildが成功する
- `twine check` が成功する
- wheelとsdistのPythonソース・型マーカー、依存関係・extra・バージョンのmetadataが一致する
- build済みwheelをinstallできる
- installされたpackage versionがRelease versionと一致する
- pip checkが成功し、インストール済みの公開名前空間、公開シンボル、型マーカー、
  GPの学習・事後予測・BoTorch獲得関数による候補生成の共通smoke testが成功する

`CHANGELOG.md` の内容やリリース日の妥当性は公開workflowでは自動検証しません。
リリース前のレビューで確認してください。

PyPIへの認証にはTrusted Publishing (OIDC) を使用します。PyPI API tokenをGitHub Secretsに保存する運用は想定していません。

## PyPI Trusted Publishing の事前設定

初回リリース前にPyPI側でTrusted Publisherを設定します。

- owner: `tanakakao`
- repository: `robotorchan`
- workflow: `publish.yml`
- environment: `pypi`

GitHub側でも `pypi` environment を作成し、必要に応じてrequired reviewerを設定してください。
これらの設定が実際に有効かどうかは、リポジトリ内のworkflowだけでは検証できません。
初回GitHub Releaseを公開する前にPyPI側のTrusted Publisher登録とGitHub側のenvironmentを確認してください。公開jobだけがこのenvironmentとOIDC権限を使用します。

## LICENSE

robotorchanはBSD-3-Clauseで公開します。配布物にはリポジトリ直下の `LICENSE` を含め、package metadataとの一致をCIで検証します。
