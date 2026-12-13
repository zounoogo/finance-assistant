"""Placeholder for poe tasks that are not implemented yet."""

import sys


def not_implemented(task: str) -> None:
    """Print an explicit message and exit with a non-zero code."""
    print(f"poe {task}: not implemented yet", file=sys.stderr)
    sys.exit(1)
