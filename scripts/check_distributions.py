"""Check the built wheel and sdist without importing robotorchan."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import tomllib
import zipfile
from email.message import Message
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def check_metadata(data: bytes, project: dict) -> None:
    """Check the distribution metadata against the declared project configuration."""
    metadata = BytesParser().parsebytes(data)
    assert canonicalize_name(metadata["Name"]) == canonicalize_name(project["name"])
    assert metadata["Version"] == project["version"]
    assert metadata["Requires-Python"] == project["requires-python"]
    assert set(metadata.get_all("Provides-Extra", [])) == set(project["optional-dependencies"])
    expected = {Requirement(value) for value in project["dependencies"]}
    for extra, values in project["optional-dependencies"].items():
        for value in values:
            requirement = Requirement(value)
            marker = f'extra == "{extra}"'
            if requirement.marker is not None:
                marker = f"({requirement.marker}) and {marker}"
            base = str(requirement).split(";", 1)[0].strip()
            expected.add(Requirement(f"{base}; {marker}"))
    actual = {Requirement(value) for value in metadata.get_all("Requires-Dist", [])}

    def normalized(requirements: set[Requirement]) -> set[tuple]:
        return {
            (
                canonicalize_name(requirement.name),
                frozenset(canonicalize_name(extra) for extra in requirement.extras),
                requirement.specifier,
                requirement.url,
                str(requirement.marker),
            )
            for requirement in requirements
        }

    assert normalized(actual) == normalized(expected), (actual, expected)
    assert "LICENSE" in metadata.get_all("License-File", [])


def _single(names: list[str], suffix: str) -> str:
    matches = [name for name in names if name.endswith(suffix)]
    assert len(matches) == 1, (suffix, matches)
    return matches[0]


def main() -> None:
    """Verify package files and metadata survive the sdist-to-wheel build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    parser.add_argument("pyproject", type=Path)
    args = parser.parse_args()
    with args.pyproject.open("rb") as stream:
        project = tomllib.load(stream)["project"]
    (wheel_path,) = args.dist.glob("*.whl")
    (sdist_path,) = args.dist.glob("*.tar.gz")
    with zipfile.ZipFile(wheel_path) as wheel, tarfile.open(sdist_path, "r:gz") as sdist:
        wheel_names = wheel.namelist()
        source_names = [member.name for member in sdist.getmembers() if member.isfile()]
        root_names = [name for name in source_names if name.count("/") == 1]
        source_root = _single(root_names, "/pyproject.toml").removesuffix("/pyproject.toml")
        prefix = f"{source_root}/src/"

        def source_bytes(name: str) -> bytes:
            stream = sdist.extractfile(name)
            assert stream is not None, name
            return stream.read()

        check_metadata(wheel.read(_single(wheel_names, ".dist-info/METADATA")), project)
        check_metadata(source_bytes(f"{source_root}/PKG-INFO"), project)
        wheel_info: Message = BytesParser().parsebytes(
            wheel.read(_single(wheel_names, ".dist-info/WHEEL"))
        )
        assert wheel_info["Root-Is-Purelib"].lower() == "true"
        assert wheel_info.get_all("Tag") == ["py3-none-any"]
        for name in wheel_names:
            assert name.startswith("robotorchan/") or ".dist-info/" in name, name

        packaged = {
            name.removeprefix(prefix)
            for name in source_names
            if name.startswith(prefix + "robotorchan/")
            and (name.endswith(".py") or name.endswith("/py.typed"))
        }
        installed = {
            name
            for name in wheel_names
            if name.startswith("robotorchan/")
            and (name.endswith(".py") or name.endswith("/py.typed"))
        }
        checkout = args.pyproject.resolve().parent / "src"
        expected = {
            file.relative_to(checkout).as_posix()
            for file in (checkout / "robotorchan").rglob("*")
            if file.is_file() and (file.suffix == ".py" or file.name == "py.typed")
        }
        assert expected == packaged, (expected - packaged, packaged - expected)
        assert packaged == installed, (packaged - installed, installed - packaged)
        assert {"robotorchan/__init__.py", "robotorchan/py.typed"} <= installed
        for name in sorted(packaged):
            assert wheel.read(name) == source_bytes(prefix + name), name
            assert wheel.read(name) == (checkout / name).read_bytes(), name
        for name in ("README.md", "LICENSE", "pyproject.toml"):
            assert f"{source_root}/{name}" in source_names
        print(f"Verified {len(packaged)} matching Python/typing files in checkout and both archives.")

    for path in (wheel_path, sdist_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{path.name}: {path.stat().st_size} bytes, sha256={digest}")


if __name__ == "__main__":
    main()
