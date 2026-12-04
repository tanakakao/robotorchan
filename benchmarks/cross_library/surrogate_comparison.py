"""Compatibility entry point for the surrogates benchmark."""

from surrogates.surrogate_comparison import SURROGATE_PROFILE, TASKS, main

__all__ = ["SURROGATE_PROFILE", "TASKS", "main"]


if __name__ == "__main__":
    main()
