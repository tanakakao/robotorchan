"""Report remote branches whose exact tips are ancestors of origin/main."""

import argparse
import json
import subprocess

from cleanup_remote_branches import merged_pr_tips


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--include-merged-prs", action="store_true")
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
    pr_tips = merged_pr_tips(base) if args.include_merged_prs else {}
    rows = []
    for line in refs.splitlines():
        ref, sha = line.split()
        name = ref.removeprefix(prefix)
        if name in {"HEAD", "main"}:
            continue
        row = {"branch": name, "sha": sha, "status": "manual_review"}
        if ref in ancestors:
            row["status"] = "ancestor"
        elif (name, sha) in pr_tips:
            row["status"] = "merged_pr"
            row["pr"] = pr_tips[(name, sha)]
        rows.append(row)
    print(json.dumps({"base": git("rev-parse", base), "branches": rows}, indent=2))


if __name__ == "__main__":
    main()
