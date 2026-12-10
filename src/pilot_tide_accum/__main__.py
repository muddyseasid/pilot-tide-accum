"""Package module runner supporting `python3 -m pilot_tide_accum`."""

from __future__ import annotations

import os
import sys

from pilot_tide_accum import __version__
from pilot_tide_accum.cli import main

_DEFAULT_SUBCOMMAND = "demo"


def resolve_argv(argv: list[str] | None = None) -> list[str]:
    """Normalize CLI arguments and apply environment default command when omitted."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        env_cmd = os.environ.get("PILOT_TIDE_DEFAULT_CMD", _DEFAULT_SUBCOMMAND).strip()
        return [env_cmd or _DEFAULT_SUBCOMMAND]
    return args


def run_entrypoint(argv: list[str] | None = None) -> int:
    """Invoke CLI main with normalized argument vector and structured exit codes."""
    args = resolve_argv(argv)
    if "--version" in args or "-V" in args:
        print(f"pilot-tide-accum {__version__}")
        return 0
    try:
        return int(main(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"pilot-tide-accum error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
