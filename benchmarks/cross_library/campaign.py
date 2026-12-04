"""Compatibility entry point for optimization campaign."""

from optimization.campaign import (
    DISTRIBUTIONS,
    ROOT,
    THREAD_ENV,
    Cell,
    execute,
    git_commit,
    main,
)

__all__ = [
    "DISTRIBUTIONS",
    "ROOT",
    "THREAD_ENV",
    "Cell",
    "execute",
    "git_commit",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
