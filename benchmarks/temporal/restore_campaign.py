"""Restore and verify the frozen Phase 18 temporal benchmark campaign.

Requires GitHub CLI authentication only when an original ZIP is absent.
No model retraining, workflow dispatch or repository mutation is performed.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

REPO = "tanakakao/robotorchan"
REVISION = "e56bbed7c72bb1d47470a24595f4c83938648dad"
RUN_ID = 48178721517
ARTIFACTS = {
    "forecast": (16225792222, "838ed754a03e217e488493979e786081866d4c1d558c7c406cac5399574d6c56"),
    "online": (16224688792, "f13821407d7aa7aed747439f74b32f0698bbc08cd51c6e5043d32de14e2e3009"),
    "scaling": (16226775047, "1e9ca6c1478dbeef7aa52e3ca0f53d031a61a711b361f36c3a2ffd4a7b7bba8c"),
    "dynamic": (16224709010, "eda551630c9b3c65b5686e56472d099c03e21d55ee45a65a2192bb55c00e6617"),
    "active": (16226078558, "25799e4819ea1d7d9a1f2cbe436559918f48655bd319e5861d01f1763b202a43"),
    "real": (16226294095, "2fe82cbe51c22682892fa74f8ab552a1d8be9bc1dcae140c489ac89d7847e8b6"),
}


def restore(source: Path, output: Path) -> dict:
    """Verify immutable archives and expand them into distinct result directories."""
    output.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for name, (artifact_id, digest) in ARTIFACTS.items():
        filename = f"github-actions-artifact-{artifact_id}.zip"
        archive = source / filename
        if archive.is_file():
            data = archive.read_bytes()
        else:
            data = subprocess.check_output(
                ["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip"]
            )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        dest = output / name
        dest.mkdir(exist_ok=True)
        saved = dest / filename
        saved.write_bytes(data)
        with ZipFile(saved) as z:
            if z.testzip() is not None:
                raise ValueError(f"Corrupt archive: {name}")
            if (
                "revision.txt" in z.namelist()
                and z.read("revision.txt").decode().strip() != REVISION
            ):
                raise ValueError(f"Revision mismatch: {name}")
            files = {}
            for member in z.infolist():
                if member.is_dir():
                    continue
                path = (dest / member.filename).resolve()
                if not path.is_relative_to(dest.resolve()) or path == saved.resolve():
                    raise ValueError(f"Unsafe archive member: {member.filename}")
                payload = z.read(member)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                files[member.filename] = {
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
        inventory[name] = {"artifact_id": artifact_id, "sha256": digest, "files": files}
    manifest = {"revision": REVISION, "run_id": RUN_ID, "artifacts": inventory}
    (output / "archive_inventory.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    restore(args.source, args.output)


if __name__ == "__main__":
    main()
