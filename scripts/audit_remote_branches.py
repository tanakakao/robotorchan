"""Report remote branches whose exact tips are ancestors of origin/main."""

import argparse
import json
import subprocess


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default="origin")
    args = parser.parse_args()
    remote = args.remote
    if git("remote", "get-url", remote) not in {
        "https://github.com/tanakakao/robotorchan.git",
        "git@github.com:tanakakao/robotorchan.git",
        "https://github.com/tanakakao/robotorchan",
    }:
        parser.error("Expected the canonical robotorchan repository.")
    if git("rev-parse", "--is-shallow-repository") != "false":
        parser.error("A complete clone is required.")
    git("fetch", "--prune", remote, f"+refs/heads/*:refs/remotes/{remote}/*")
    base = f"refs/remotes/{remote}/main"
    prefix = f"refs/remotes/{remote}/"
    merged = git("for-each-ref", "--merged", base, "--format=%(refname)", prefix)
    refs = git("for-each-ref", "--format=%(refname) %(objectname)", prefix)
    ancestors = set(merged.splitlines())
    rows = []
    for line in refs.splitlines():
        ref, sha = line.split()
        name = ref.removeprefix(prefix)
        if name in {"HEAD", "main"}:
            continue
        rows.append(
            {
                "branch": name,
                "sha": sha,
                "status": "ancestor" if ref in ancestors else "manual_review",
            }
        )
    print(json.dumps({"base": git("rev-parse", base), "branches": rows}, indent=2))


if __name__ == "__main__":
    main()
