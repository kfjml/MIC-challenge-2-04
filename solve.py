"""Challenge entry point. Use python -m pipeline.v2.solve for research options."""
from pipeline.v2.solve import main as _main


def main(argv: list[str] | None = None) -> None:
    _main(argv, experimental=False)


if __name__ == "__main__":
    main()
