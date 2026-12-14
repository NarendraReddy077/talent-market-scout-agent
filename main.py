"""Convenience entrypoint: run CLI (`python main.py ...`) or Web UI (`python main.py --web`)."""

import sys

from talent_scout.cli import main as cli_main
from talent_scout.web import run_server


def main() -> int:
    if "--web" in sys.argv:
        run_server()
        return 0
    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
