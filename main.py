"""Convenience entrypoint: run CLI (`uv run python main.py ...`) or Web UI (`uv run python main.py --web`)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> int:
    try:
        from talent_scout.cli import main as cli_main
        from talent_scout.web import run_server
    except ModuleNotFoundError as exc:
        print(
            f"Missing dependency '{exc.name}'. Run using the project's virtual environment:\n"
            "  uv run python main.py --web\n"
            "  uv run scout --role \"Data Analyst\" --location \"Bangalore\"\n"
            "Or activate .venv first:\n"
            "  .\\.venv\\Scripts\\Activate.ps1",
            file=sys.stderr,
        )
        return 1

    if "--web" in sys.argv:
        run_server()
        return 0
    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
