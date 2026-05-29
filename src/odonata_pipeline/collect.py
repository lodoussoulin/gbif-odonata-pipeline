import logging
import time
from pathlib import Path

import pandas as pd
import pygbif.occurrences as occ

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def fetch_occurrences(config: dict, output_path: Path | None = None) -> pd.DataFrame:
    """Fetch Odonata occurrences from the GBIF API and persist them as Parquet.

    Paginates through all results matching the taxon key and country defined in
    *config*, excluding records flagged with ``hasGeospatialIssue`` by GBIF.

    Args:
        config: Pipeline configuration dict as returned by ``load_config()``.
            Required keys: ``config["gbif"]["taxon_key"]``,
            ``config["gbif"]["country"]``, ``config["gbif"]["page_limit"]``,
            ``config["paths"]["raw"]``.
        output_path: Destination Parquet file. Defaults to
            ``config["paths"]["raw"]`` resolved from the project root.

    Returns:
        DataFrame of raw occurrences (one row per GBIF record).

    Raises:
        ValueError: If a required config key is absent.
    """
    try:
        gbif_cfg = config["gbif"]
        taxon_key = int(gbif_cfg["taxon_key"])
        country = str(gbif_cfg["country"])
        page_limit = int(gbif_cfg.get("page_limit", 300))
        max_occ = gbif_cfg.get("max_occurrences")
        max_occurrences = int(max_occ) if max_occ is not None else None
    except KeyError as exc:
        raise ValueError(f"Missing required config key: {exc}") from exc

    if output_path is None:
        try:
            output_path = _PROJECT_ROOT / config["paths"]["raw"]
        except KeyError as exc:
            raise ValueError(f"Missing required config key: {exc}") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = _paginate_occurrences(taxon_key, country, page_limit, max_occurrences)

    if not records:
        logger.warning("GBIF returned 0 occurrences — writing empty Parquet file")
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(records)
        logger.info("Fetched %d occurrences (%d columns)", len(df), len(df.columns))

    df.to_parquet(output_path, index=False, engine="pyarrow")
    logger.info("Raw occurrences saved to %s", output_path)

    return df


def _paginate_occurrences(
    taxon_key: int,
    country: str,
    page_limit: int,
    max_occurrences: int | None = None,
) -> list[dict]:
    """Collect all pages of GBIF occurrence search results.

    Args:
        taxon_key: GBIF taxon key (e.g. 789 for Odonata).
        country: ISO 3166-1 alpha-2 country code (e.g. ``"FR"``).
        page_limit: Number of records per API request (max 300).
        max_occurrences: Hard cap on total records collected. ``None`` means
            no limit (fetch everything). Useful for quick test runs.

    Returns:
        Flat list of occurrence dicts as returned by the GBIF API.
    """
    records: list[dict] = []
    offset = 0

    while True:
        logger.debug("Fetching page offset=%d limit=%d", offset, page_limit)

        response = occ.search(
            taxonKey=taxon_key,
            country=country,
            hasGeospatialIssue=False,
            limit=page_limit,
            offset=offset,
        )

        page = response.get("results", [])
        records.extend(page)
        logger.debug(
            "Page retrieved: %d records (running total: %d / %s declared)",
            len(page),
            len(records),
            response.get("count", "?"),
        )

        if max_occurrences is not None and len(records) >= max_occurrences:
            records = records[:max_occurrences]
            logger.info("max_occurrences=%d reached — stopping pagination", max_occurrences)
            break

        if response.get("endOfRecords", True):
            break

        offset += page_limit
        time.sleep(0.1)  # respecter le fair-use GBIF

    logger.info("Pagination complete — %d total records fetched", len(records))
    return records
