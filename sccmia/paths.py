from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[0]


def project_path(*parts: str, create: bool = False) -> Path:
    path = PACKAGE_ROOT.joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def resolve_relative_path(base: str | Path, relative_path: str | Path) -> Path:
    return Path(base).joinpath(relative_path).resolve()
