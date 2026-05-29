import logging
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Racine du projet : src/odonata_pipeline/config.py → ../../..
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "pipeline.yaml"
_ENV_PATH = _PROJECT_ROOT / ".env"

# Variables d'environnement requises → clé courte retournée
_GBIF_CREDENTIAL_KEYS: dict[str, str] = {
    "GBIF_USERNAME": "username",
    "GBIF_PASSWORD": "password",
    "GBIF_EMAIL": "email",
}


def load_config(config_path: Path | None = None) -> dict:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file. Defaults to
            ``config/pipeline.yaml`` at the project root.

    Returns:
        Parsed configuration as a nested dict.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the file is empty or not a valid YAML mapping.
    """
    path = config_path or _DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    logger.info("Loading config from %s", path)

    with path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(
            f"Config file must be a YAML mapping, got {type(config).__name__}: {path}"
        )

    logger.debug("Config loaded — %d top-level sections", len(config))
    return config


def get_gbif_credentials() -> dict[str, str]:
    """Load GBIF download API credentials from the environment.

    Reads ``GBIF_USERNAME``, ``GBIF_PASSWORD``, and ``GBIF_EMAIL`` from the
    environment, loading ``.env`` first if the file exists.

    Returns:
        Dict with keys ``username``, ``password``, ``email``.

    Raises:
        EnvironmentError: If any required variable is absent or empty.
    """
    if _ENV_PATH.exists():
        load_dotenv(_ENV_PATH)
    else:
        logger.warning(
            ".env not found at %s — falling back to environment variables", _ENV_PATH
        )

    credentials: dict[str, str] = {}
    missing: list[str] = []

    for env_key, short_key in _GBIF_CREDENTIAL_KEYS.items():
        value = os.environ.get(env_key, "").strip()
        if not value:
            missing.append(env_key)
        else:
            credentials[short_key] = value

    if missing:
        raise EnvironmentError(
            f"Missing GBIF credentials: {', '.join(missing)}. "
            f"Add them to {_ENV_PATH} (see .env.example)."
        )

    logger.info("GBIF credentials loaded for user '%s'", credentials["username"])
    return credentials
