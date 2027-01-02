"""Inventory residual remote branches without deleting or modifying them."""

import json
import subprocess

from cleanup_remote_branches import REPO, pages, protected_names, run


def compare(base: str, head: str) -> dict:
    counts = run("git", "rev-list", "--left-right", "--count", f"{base}...{head}")
    behind, ahead = map(int, counts.split())
    return {"ahead": ahead, "behind": behind}


def main() -> None:
    urls = {
        f"https://github.com/{REPO}.git",
        f"https://github.com/{REPO}",
        f"git@github.com:{REPO}.git",
    }
    if run("git", "remote", "get-url", "origin") not in urls:
        raise SystemExit("Unexpected origin URL")
    if run("git", "rev-parse", "--is-shallow-repository") != "false":
        raise SystemExit("A complete clone is required")
    run("git", "fetch", "--prune", "origin", "+refs/heads/*:refs/remotes/origin/*")
    prefix = "refs/remotes/origin/"
    base = run("git", "rev-parse", prefix + "main")
    excluded = protected_names()
    pulls = pages(f"repos/{REPO}/pulls?state=all&per_page=100")
    by_head = {}
    for pull in pulls:
        head = pull["head"]
        repo = head.get("repo")
        if repo and repo["full_name"].lower() == REPO.lower():
            by_head.setdefault(head["ref"], []).append(pull)
    rows = []
    refs = run("git", "for-each-ref", "--format=%(refname) %(objectname)", prefix)
    for line in refs.splitlines():
        ref, sha = line.split()
        name = ref.removeprefix(prefix)
        if name == "HEAD":
            continue
        row = {
            "branch": name,
            "sha": sha,
            "main_comparison": compare(base, sha),
            "status": "protected" if name in excluded else "manual_review",
            "pulls": [],
        }
        for pull in sorted(by_head.get(name, []), key=lambda p: p["number"]):
            tip = pull["head"]["sha"]
            merge = pull.get("merge_commit_sha")
            entry = {
                "number": pull["number"],
                "title": pull["title"],
                "state": pull["state"],
                "base": pull["base"]["ref"],
                "head_sha": tip,
                "merged_at": pull.get("merged_at"),
                "merge_commit_sha": merge,
                "exact_tip": tip == sha,
                "body": pull.get("body"),
            }
            exists = subprocess.run(
                ["git", "cat-file", "-e", f"{tip}^{{commit}}"],
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            if exists == 0:
                entry["tip_comparison"] = compare(tip, sha)
                entry["changed_files"] = run("git", "diff", "--name-status", tip, sha).splitlines()
            if merge and pull.get("merged_at") and entry["base"] == "main":
                reachable = subprocess.run(
                    ["git", "merge-base", "--is-ancestor", merge, base],
                    stderr=subprocess.DEVNULL,
                    check=False,
                ).returncode == 0
                entry["merge_reachable"] = reachable
                if reachable and tip == sha and name not in excluded:
                    row["status"] = "merged_pr"
            row["pulls"].append(entry)
        if name not in excluded and row["main_comparison"]["ahead"] == 0:
            row["status"] = "ancestor"
        rows.append(row)
    print(json.dumps({"base": base, "branches": rows}, indent=2))


if __name__ == "__main__":
    main()
