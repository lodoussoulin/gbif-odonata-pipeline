import logging
from datetime import date
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CURRENT_YEAR = date.today().year

# ---------------------------------------------------------------------------
# Flag name constants (nomenclature SINP, SCREAMING_SNAKE_CASE)
# Ces constantes sont les seules sources de vérité pour les noms de flags.
# Ne jamais passer leurs valeurs littérales en dur ailleurs dans le code.
# ---------------------------------------------------------------------------

COORDINATES_NULL_ISLAND = "COORDINATES_NULL_ISLAND"
COORDINATES_COUNTRY_CENTROID = "COORDINATES_COUNTRY_CENTROID"
COORDINATES_DEPARTMENT_CENTROID = "COORDINATES_DEPARTMENT_CENTROID"
COORDINATE_UNCERTAINTY_MISSING = "COORDINATE_UNCERTAINTY_MISSING"
COORDINATE_UNCERTAINTY_HIGH = "COORDINATE_UNCERTAINTY_HIGH"
DATE_YEAR_INVALID = "DATE_YEAR_INVALID"
DATE_MONTH_MISSING = "DATE_MONTH_MISSING"
HABITAT_NO_WATER_NEARBY = "HABITAT_NO_WATER_NEARBY"

# Ordre canonique utilisé pour construire quality_flags et calculer le score.
ALL_FLAGS: list[str] = [
    COORDINATES_NULL_ISLAND,
    COORDINATES_COUNTRY_CENTROID,
    COORDINATES_DEPARTMENT_CENTROID,
    COORDINATE_UNCERTAINTY_MISSING,
    COORDINATE_UNCERTAINTY_HIGH,
    DATE_YEAR_INVALID,
    DATE_MONTH_MISSING,
    HABITAT_NO_WATER_NEARBY,
]

# Pénalité déduite de 100 pour chaque flag actif.
_SCORE_PENALTIES: dict[str, int] = {
    COORDINATES_NULL_ISLAND: 50,
    COORDINATES_COUNTRY_CENTROID: 40,
    COORDINATES_DEPARTMENT_CENTROID: 30,
    COORDINATE_UNCERTAINTY_MISSING: 15,
    COORDINATE_UNCERTAINTY_HIGH: 10,
    DATE_YEAR_INVALID: 30,
    DATE_MONTH_MISSING: 5,
    HABITAT_NO_WATER_NEARBY: 20,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_quality_checks(
    df: pd.DataFrame, config: dict, output_path: Path | None = None
) -> tuple[pd.DataFrame, dict]:
    """Run all quality checks, compute scores, and return a quality report.

    Applies flags in order: coordinate anomalies, coordinate uncertainty,
    temporal issues. Then builds the ``quality_flags`` (pipe-separated string)
    and ``quality_score`` (0–100) columns.

    Args:
        df: Cleaned occurrences (output of ``run_cleaning_pipeline()``).
        config: Pipeline configuration dict (from ``load_config()``).
        output_path: Destination Parquet. Defaults to
            ``config["paths"]["quality"]`` from the project root.

    Returns:
        Tuple of (flagged DataFrame, quality report dict).

    Raises:
        ValueError: If ``output_path`` is ``None`` and the config key is absent.
    """
    if df.empty:
        report = generate_quality_report(df)
        _save(df, config, output_path)
        return df.copy(), report

    logger.info("Quality checks started on %d rows", len(df))

    df = df.copy()
    df = flag_suspicious_coordinates(df, config)
    df = _flag_coordinate_uncertainty(df, config)
    df = _flag_temporal_issues(df)

    df["quality_flags"] = _build_flags_column(df)
    df["quality_score"] = compute_quality_score(df)

    report = generate_quality_report(df)

    n_flagged = int((df["quality_flags"] != "").sum())
    logger.info(
        "Quality checks complete — %d/%d rows flagged (mean score: %.1f)",
        n_flagged,
        len(df),
        float(df["quality_score"].mean()),
    )

    _save(df, config, output_path)
    return df, report


def flag_suspicious_coordinates(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Flag rows with suspicious coordinate patterns.

    Adds three boolean columns to *df* (in-place):

    - ``COORDINATES_NULL_ISLAND``: coordinates are exactly (0°N, 0°E).
    - ``COORDINATES_COUNTRY_CENTROID``: coordinates fall within
      ``tolerance_deg`` of the country centroid defined in
      ``config["quality"]["country_centroid"]``.
    - ``COORDINATES_DEPARTMENT_CENTROID``: coordinates fall within the same
      tolerance of any centroid listed in
      ``config["quality"]["department_centroids"]``.

    All centroid coordinates and tolerances are read exclusively from *config*
    — nothing is hardcoded in this function.

    Args:
        df: DataFrame with ``decimalLatitude`` and ``decimalLongitude`` columns.
        config: Pipeline config dict.

    Returns:
        Same DataFrame object with flag columns added.
    """
    _COORD_FLAGS = (
        COORDINATES_NULL_ISLAND,
        COORDINATES_COUNTRY_CENTROID,
        COORDINATES_DEPARTMENT_CENTROID,
    )

    if "decimalLatitude" not in df.columns or "decimalLongitude" not in df.columns:
        logger.warning("Coordinate columns absent — coordinate flags set to False")
        for flag in _COORD_FLAGS:
            df[flag] = False
        return df

    lat = df["decimalLatitude"]
    lon = df["decimalLongitude"]

    # Null Island : (0°N, 0°E) est une valeur par défaut universellement reconnue.
    df[COORDINATES_NULL_ISLAND] = lat.eq(0.0) & lon.eq(0.0)

    quality_cfg = config.get("quality", {})
    centroid_cfg = quality_cfg.get("country_centroid", {})
    tol = float(centroid_cfg.get("tolerance_deg", 0.05))

    if centroid_cfg:
        df[COORDINATES_COUNTRY_CENTROID] = _near(
            lat, lon,
            float(centroid_cfg["lat"]),
            float(centroid_cfg["lon"]),
            tol,
        )
    else:
        logger.warning("config['quality']['country_centroid'] absent — flag set to False")
        df[COORDINATES_COUNTRY_CENTROID] = False

    dept_centroids = quality_cfg.get("department_centroids", [])
    if dept_centroids:
        dept_mask = pd.Series(False, index=df.index)
        for c in dept_centroids:
            dept_mask |= _near(lat, lon, float(c["lat"]), float(c["lon"]), tol)
        df[COORDINATES_DEPARTMENT_CENTROID] = dept_mask
    else:
        df[COORDINATES_DEPARTMENT_CENTROID] = False

    logger.info(
        "Coordinate flags — NullIsland:%d CountryCentroid:%d DeptCentroid:%d",
        int(df[COORDINATES_NULL_ISLAND].sum()),
        int(df[COORDINATES_COUNTRY_CENTROID].sum()),
        int(df[COORDINATES_DEPARTMENT_CENTROID].sum()),
    )
    return df


def compute_quality_score(df: pd.DataFrame) -> pd.Series:
    """Compute a quality score (0–100) for each occurrence.

    Starts from 100 and deducts the penalty defined in ``_SCORE_PENALTIES``
    for each active flag column present in *df*. The result is clamped to
    ``[0, 100]``.

    Args:
        df: DataFrame containing boolean flag columns (any subset of
            ``ALL_FLAGS``).

    Returns:
        Integer ``Series`` of scores aligned to ``df.index``.
    """
    score = pd.Series(100, index=df.index, dtype=int)
    for flag, penalty in _SCORE_PENALTIES.items():
        if flag in df.columns:
            score -= df[flag].astype(int) * penalty
    return score.clip(lower=0, upper=100)


def generate_quality_report(df: pd.DataFrame) -> dict:
    """Summarise quality metrics across all occurrences.

    Args:
        df: DataFrame after ``run_quality_checks()`` (should contain boolean
            flag columns and a ``quality_score`` column).

    Returns:
        Dict with keys:

        - ``total``: total row count.
        - ``flagged_any`` / ``flagged_any_pct``: rows with ≥ 1 active flag.
        - ``coord_suspicious``: rows with a coordinate flag.
        - ``date_suspicious``: rows with a temporal flag.
        - ``score_distribution``: dict of mean / min / max / median /
          pct_above_80 (empty dict when *df* is empty).
    """
    if df.empty:
        return {
            "total": 0,
            "flagged_any": 0,
            "flagged_any_pct": 0.0,
            "coord_suspicious": 0,
            "date_suspicious": 0,
            "score_distribution": {},
        }

    _COORD_FLAGS = (
        COORDINATES_NULL_ISLAND,
        COORDINATES_COUNTRY_CENTROID,
        COORDINATES_DEPARTMENT_CENTROID,
    )
    _DATE_FLAGS = (DATE_YEAR_INVALID, DATE_MONTH_MISSING)

    def _union(*flags: str) -> pd.Series:
        mask = pd.Series(False, index=df.index)
        for f in flags:
            if f in df.columns:
                mask |= df[f].fillna(False)
        return mask

    any_flagged = _union(*ALL_FLAGS)
    coord_suspicious = _union(*_COORD_FLAGS)
    date_suspicious = _union(*_DATE_FLAGS)

    report: dict = {
        "total": len(df),
        "flagged_any": int(any_flagged.sum()),
        "flagged_any_pct": round(float(any_flagged.mean()) * 100, 1),
        "coord_suspicious": int(coord_suspicious.sum()),
        "date_suspicious": int(date_suspicious.sum()),
    }

    if "quality_score" in df.columns and len(df) > 0:
        score = df["quality_score"]
        report["score_distribution"] = {
            "mean": round(float(score.mean()), 1),
            "min": int(score.min()),
            "max": int(score.max()),
            "median": float(score.median()),
            "pct_above_80": round(float((score >= 80).mean()) * 100, 1),
        }
    else:
        report["score_distribution"] = {}

    return report


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _flag_coordinate_uncertainty(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Flag missing or high coordinateUncertaintyInMeters."""
    col = "coordinateUncertaintyInMeters"
    if col not in df.columns:
        logger.warning("'%s' absent — uncertainty flags set to False", col)
        df[COORDINATE_UNCERTAINTY_MISSING] = False
        df[COORDINATE_UNCERTAINTY_HIGH] = False
        return df

    threshold = float(config.get("quality", {}).get("max_coordinate_uncertainty_m", 10000))
    is_missing = df[col].isna()
    df[COORDINATE_UNCERTAINTY_MISSING] = is_missing
    df[COORDINATE_UNCERTAINTY_HIGH] = (~is_missing) & df[col].gt(threshold)
    return df


def _flag_temporal_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Flag implausible or incomplete date information."""
    if "year" in df.columns:
        df[DATE_YEAR_INVALID] = df["year"].gt(_CURRENT_YEAR)
    else:
        df[DATE_YEAR_INVALID] = False

    if "month" in df.columns and "year" in df.columns:
        df[DATE_MONTH_MISSING] = df["month"].isna() & df["year"].notna()
    else:
        df[DATE_MONTH_MISSING] = False

    return df


def _near(
    lat: pd.Series,
    lon: pd.Series,
    ref_lat: float,
    ref_lon: float,
    tolerance: float,
) -> pd.Series:
    """Return True where (lat, lon) is within *tolerance* degrees of (ref_lat, ref_lon)."""
    return (lat - ref_lat).abs().le(tolerance) & (lon - ref_lon).abs().le(tolerance)


def _build_flags_column(df: pd.DataFrame) -> pd.Series:
    """Return pipe-separated active flag names for each row (empty string if none)."""
    active = [f for f in ALL_FLAGS if f in df.columns]
    if not active:
        return pd.Series("", index=df.index)
    return df[active].apply(
        lambda row: "|".join(flag for flag, val in row.items() if val),
        axis=1,
    )


def _save(df: pd.DataFrame, config: dict, output_path: Path | None) -> None:
    if output_path is None:
        try:
            output_path = _PROJECT_ROOT / config["paths"]["quality"]
        except KeyError as exc:
            raise ValueError(f"Missing required config key: {exc}") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Quality-flagged data saved to %s", output_path)
