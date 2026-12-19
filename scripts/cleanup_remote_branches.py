"""Plan or explicitly apply conservative deletion of merged remote branches."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

REPO = "tanakakao/robotorchan"


def run(*args: str) -> str:
    return subprocess.check_output(args, encoding="utf-8").strip()


def pages(endpoint: str) -> list:
    output = run("gh", "api", "--hostname", "github.com", "--paginate", "--slurp", endpoint)
    return [item for page in json.loads(output) for item in page]


def merged_pr_tips(base: str) -> dict[tuple[str, str], int]:
    """Return exact branch tips with a merged PR reachable from main."""
    pulls = pages(f"repos/{REPO}/pulls?state=closed&base=main&per_page=100")
    result = {}
    for pull in pulls:
        head = pull["head"]
        repo = head.get("repo")
        merge_sha = pull.get("merge_commit_sha")
        if not (
            pull.get("merged_at")
            and merge_sha
            and repo
            and repo["full_name"].lower() == REPO.lower()
            and pull["base"]["ref"] == "main"
        ):
            continue
        if (
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", merge_sha, base],
                check=False,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        ):
            result[(head["ref"], head["sha"])] = pull["number"]
    return result


def protected_names() -> set[str]:
    branches = pages(f"repos/{REPO}/branches?per_page=100")
    pulls = pages(f"repos/{REPO}/pulls?state=open&per_page=100")
    names = {"main"}
    names.update(b["name"] for b in branches if b["protected"])
    for pull in pulls:
        for side in ("head", "base"):
            names.add(pull[side]["ref"])
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 100:
        parser.error("--limit must be between 1 and 100")
    if shutil.which("git") is None:
        parser.error("Git is required and must be on PATH.")
    if shutil.which("gh") is None:
        parser.error("GitHub CLI is required. On Windows: winget install --id GitHub.cli --exact")
    try:
        run("gh", "auth", "status", "--hostname", "github.com")
    except subprocess.CalledProcessError:
        parser.error("Authenticate first: gh auth login --hostname github.com")
    urls = {
        f"https://github.com/{REPO}.git",
        f"https://github.com/{REPO}",
        f"git@github.com:{REPO}.git",
    }
    if run("git", "remote", "get-url", "origin") not in urls:
        parser.error("Unexpected origin fetch URL")
    if run("git", "remote", "get-url", "--push", "origin") not in urls:
        parser.error("Unexpected origin push URL")
    if run("git", "rev-parse", "--is-shallow-repository") != "false":
        parser.error("A complete clone is required")
    audit = json.loads(args.audit.read_text(encoding="utf-8-sig"))
    run("git", "fetch", "--prune", "origin", "+refs/heads/*:refs/remotes/origin/*")
    base = "refs/remotes/origin/main"
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", audit["base"], base], check=False
    ).returncode:
        parser.error("Audit base is not an ancestor of current main")
    excluded = protected_names()
    prefix = "refs/remotes/origin/"
    merged = run("git", "for-each-ref", "--merged", base, "--format=%(refname)", prefix)
    refs = run("git", "for-each-ref", "--format=%(refname) %(objectname)", prefix)
    tips = dict(line.split() for line in refs.splitlines())
    ancestors = set(merged.splitlines())
    pr_tips = (
        merged_pr_tips(base)
        if any(row["status"] == "merged_pr" for row in audit["branches"])
        else {}
    )
    candidates = []
    for row in audit["branches"]:
        name, sha = row["branch"], row["sha"]
        ref = prefix + name
        if (
            name not in excluded
            and name != "HEAD"
            and (
                (row["status"] == "ancestor" and ref in ancestors)
                or (
                    row["status"] == "merged_pr"
                    and pr_tips.get((name, sha)) == row.get("pr")
                    and (name, sha) in pr_tips
                )
            )
            and tips.get(ref) == sha
        ):
            candidates.append((name, sha))
    print(json.dumps({"eligible": len(candidates), "apply": args.apply}), flush=True)
    batch = candidates[: args.limit]
    for name, sha in batch:
        print(json.dumps({"branch": name, "sha": sha}), flush=True)
    if not args.apply or not batch:
        return
    latest_excluded = protected_names()
    if any(name in latest_excluded for name, _ in batch):
        parser.error("Protection or open PR changed; rerun audit")
    leases = [f"--force-with-lease=refs/heads/{name}:{sha}" for name, sha in batch]
    deletions = [f":refs/heads/{name}" for name, _ in batch]
    subprocess.run(["git", "push", "--atomic", *leases, "origin", *deletions], check=True)
    print(json.dumps({"deleted": len(batch)}), flush=True)


if __name__ == "__main__":
    main()
