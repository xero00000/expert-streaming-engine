"""Module entrypoint so `python -m ese_agent` launches the CLI directly."""

from ese_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
