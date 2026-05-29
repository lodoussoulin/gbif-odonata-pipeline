import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def run_cleaning_pipeline(
    df: pd.DataFrame, config: dict, output_path: Path | None = None
) -> pd.DataFrame:
    """Apply all cleaning steps to a raw GBIF occurrence DataFrame.

    Steps applied in order:
    1. Drop rows with duplicate ``gbifID`` (keep first occurrence).
    2. Remove rows where ``occurrenceStatus`` is ``ABSENT``.
    3. Cast ``decimalLatitude`` / ``decimalLongitude`` to ``float64``.
    4. Cast ``year``, ``month``, ``day`` to numeric (nullable).

    Rows with missing ``coordinateUncertaintyInMeters``, suspicious
    coordinates (Null Island, centroids), or implausible dates are
    **preserved** — they are handled by ``quality.py``.

    Args:
        df: Raw occurrences as returned by ``fetch_occurrences()``.
        config: Pipeline configuration dict (from ``load_config()``).
        output_path: Destination Parquet file. Defaults to
            ``config["paths"]["processed"]`` from the project root.

    Returns:
        Cleaned DataFrame (new object; input is not mutated).

    Raises:
        ValueError: If ``output_path`` is ``None`` and
            ``config["paths"]["processed"]`` is missing.
    """
    if df.empty:
        logger.warning("Input DataFrame is empty — skipping cleaning steps")
        _save(df, config, output_path)
        return df.copy()

    logger.info("Cleaning pipeline started on %d rows", len(df))

    df = df.copy()
    df = _drop_gbif_id_duplicates(df)
    df = _remove_absent_occurrences(df)
    df = _cast_coordinates(df)
    df = _cast_dates(df)

    logger.info("Cleaning complete — %d rows retained", len(df))
    _save(df, config, output_path)
    return df


# ---------------------------------------------------------------------------
# Private cleaning steps
# ---------------------------------------------------------------------------

def _drop_gbif_id_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows sharing a ``gbifID`` with an earlier row."""
    if "gbifID" not in df.columns:
        logger.warning("Column 'gbifID' absent — deduplication skipped")
        return df
    before = len(df)
    df = df.drop_duplicates(subset=["gbifID"], keep="first").reset_index(drop=True)
    removed = before - len(df)
    if removed:
        logger.info("Dropped %d row(s) with duplicate gbifID", removed)
    return df


def _remove_absent_occurrences(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where ``occurrenceStatus`` equals ``ABSENT`` (case-insensitive)."""
    if "occurrenceStatus" not in df.columns:
        logger.warning("Column 'occurrenceStatus' absent — ABSENT filter skipped")
        return df
    before = len(df)
    absent_mask = df["occurrenceStatus"].str.upper().eq("ABSENT")
    df = df[~absent_mask].reset_index(drop=True)
    removed = before - len(df)
    if removed:
        logger.info("Removed %d ABSENT occurrence(s)", removed)
    return df


def _cast_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce latitude and longitude columns to ``float64``."""
    for col in ("decimalLatitude", "decimalLongitude"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _cast_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce year / month / day to numeric, preserving ``NaN`` for partials."""
    for col in ("year", "month", "day"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _save(df: pd.DataFrame, config: dict, output_path: Path | None) -> None:
    if output_path is None:
        try:
            output_path = _PROJECT_ROOT / config["paths"]["processed"]
        except KeyError as exc:
            raise ValueError(f"Missing required config key: {exc}") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Cleaned data saved to %s", output_path)
