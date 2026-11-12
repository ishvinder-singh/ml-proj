"""The team's shared loader for the P2 dataset: `from tcs import load, paths`.

Each person's own implementation lives in their folder under notebooks/."""

from . import load, paths  # noqa: F401

__all__ = ["load", "paths"]
