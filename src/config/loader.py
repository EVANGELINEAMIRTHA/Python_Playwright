from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

import yaml  # type: ignore[import-untyped]
from dotenv import load_dotenv


def load_environment(path: Path | None = None) -> None:
    """Load an optional local environment file without overriding the process."""
    env_file = (
        path if path is not None else Path(__file__).resolve().parents[2] / ".env"
    )
    load_dotenv(dotenv_path=env_file, override=False)


def validate_configuration(directory: Path | None = None) -> None:
    from src.discovery.scheduler import load_schedule
    from src.filtering.models import load_filter_config
    from src.intelligence.match_models import load_match_weights

    root = (
        directory
        if directory is not None
        else Path(__file__).resolve().parents[2] / "config"
    )
    for name, loader in (
        ("discovery.yaml", load_schedule),
        ("job_preferences.yaml", load_filter_config),
        ("matching.yaml", load_match_weights),
    ):
        try:
            loader(root / name)
        except (OSError, ValueError, ZoneInfoNotFoundError, yaml.YAMLError) as exc:
            raise ValueError(
                f"Invalid configuration in {name} ({type(exc).__name__}); "
                "check the file"
            ) from None
