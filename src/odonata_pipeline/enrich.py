"""Enrichissement spatial IGN — détection d'habitats aquatiques.

Requête le WFS IGN Géoplateforme (BDTOPO V3) pour récupérer les cours d'eau
autour des occurrences, puis flag les observations biologiquement suspectes
car trop éloignées de tout habitat aquatique.
"""
import logging
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape
from shapely.validation import make_valid

logger = logging.getLogger(__name__)

_RETRY_SLEEP: float = 5.0


# ---------------------------------------------------------------------------
# Public functions (in dependency order per CLAUDE.md §9)
# ---------------------------------------------------------------------------

def build_tiles(bbox: dict, tile_size_deg: float) -> list[dict]:
    """Decompose a bounding box into square tiles of *tile_size_deg* degrees.

    Args:
        bbox: Dict with keys ``min_lat``, ``max_lat``, ``min_lon``, ``max_lon``.
        tile_size_deg: Size of each tile in decimal degrees (e.g. 0.5).

    Returns:
        List of dicts with the same four keys, one per tile.
    """
    tiles = []
    lat = bbox["min_lat"]
    while lat < bbox["max_lat"]:
        lon = bbox["min_lon"]
        while lon < bbox["max_lon"]:
            tiles.append({
                "min_lat": lat,
                "max_lat": min(lat + tile_size_deg, bbox["max_lat"]),
                "min_lon": lon,
                "max_lon": min(lon + tile_size_deg, bbox["max_lon"]),
            })
            lon += tile_size_deg
        lat += tile_size_deg
    return tiles


def fetch_water_bodies(bbox: dict, config: dict) -> gpd.GeoDataFrame:
    """Fetch IGN BDTOPO water features for a single bounding box tile.

    Queries all layers listed in ``config["enrichment"]["layers"]`` in
    sequence via :func:`_fetch_single_layer`, then merges and deduplicates
    the results by ``featureId``. Each returned feature carries a ``layer``
    column identifying its source.

    Args:
        bbox: Tile bounds with keys ``min_lat``, ``max_lat``, ``min_lon``,
            ``max_lon``.
        config: Pipeline configuration dict.

    Returns:
        GeoDataFrame with columns ``featureId``, ``layer``, and ``geometry``
        (CRS=EPSG:4326). Returns an empty GeoDataFrame when all layers fail.
    """
    cfg = config["enrichment"]
    layers: list[str] = cfg["layers"]

    frames: list[gpd.GeoDataFrame] = []
    for layer in layers:
        logger.debug("Requête WFS couche %s", layer)
        gdf = _fetch_single_layer(bbox, cfg, layer)
        if not gdf.empty:
            frames.append(gdf)

    if not frames:
        return _empty_water_gdf()

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["featureId"]).copy()
    return gpd.GeoDataFrame(merged, geometry="geometry", crs="EPSG:4326")


def fetch_all_water(df: pd.DataFrame, config: dict) -> gpd.GeoDataFrame:
    """Fetch all IGN BDTOPO water features covering the occurrences in *df*.

    Computes a global bounding box (plus 0.1° padding), splits it into tiles
    via :func:`build_tiles`, and calls :func:`fetch_water_bodies` for each tile
    with a ``config["enrichment"]["wfs_sleep"]`` second sleep between
    requests. Deduplicates features by ``featureId`` across tiles.

    Args:
        df: DataFrame with ``decimalLatitude`` and ``decimalLongitude`` columns.
        config: Pipeline configuration dict.

    Returns:
        Consolidated GeoDataFrame (EPSG:4326) with columns ``featureId`` and
        ``geometry``, deduplicated by featureId.
    """
    lat = df["decimalLatitude"].dropna()
    lon = df["decimalLongitude"].dropna()
    if lat.empty or lon.empty:
        logger.warning("Aucune coordonnée valide — pas d'enrichissement IGN")
        return _empty_water_gdf()

    padding = 0.1
    bbox = {
        "min_lat": float(lat.min()) - padding,
        "max_lat": float(lat.max()) + padding,
        "min_lon": float(lon.min()) - padding,
        "max_lon": float(lon.max()) + padding,
    }

    cfg = config["enrichment"]
    tiles = build_tiles(bbox, cfg["tile_size_deg"])
    sleep_sec: float = cfg["wfs_sleep"]

    frames: list[gpd.GeoDataFrame] = []
    seen_ids: set[str] = set()

    for i, tile in enumerate(tiles):
        if i > 0:
            time.sleep(sleep_sec)
        logger.debug("Tuile %d/%d : %s", i + 1, len(tiles), tile)
        gdf = fetch_water_bodies(tile, config)
        if not gdf.empty:
            new_rows = gdf[~gdf["featureId"].isin(seen_ids)]
            seen_ids.update(new_rows["featureId"].tolist())
            frames.append(new_rows)

    if not frames:
        return _empty_water_gdf()
    return pd.concat(frames, ignore_index=True)


def flag_no_water_nearby(
    df: pd.DataFrame,
    water_gdf: gpd.GeoDataFrame,
    radius_m: float,
) -> pd.DataFrame:
    """Flag occurrences that have no IGN water feature within *radius_m* metres.

    Reprojects both datasets to EPSG:2154 (Lambert-93) for metric buffering,
    applies :func:`shapely.validation.make_valid` on water geometries before
    the spatial join, then adds two columns to a copy of *df*:

    - ``HABITAT_NO_WATER_NEARBY`` (bool): True when no water is within radius.
    - ``flag_habitat_reason`` (str): Human-readable explanation, or ``""``
      when the occurrence is not flagged.

    Rows with NaN coordinates are left with both columns set to ``False``/``""``.

    Args:
        df: Occurrences DataFrame (with ``decimalLatitude``/``decimalLongitude``).
        water_gdf: Water bodies GeoDataFrame in any CRS (will be reprojected).
        radius_m: Buffer radius in metres.

    Returns:
        Copy of *df* with the two extra columns.
    """
    result = df.copy()
    result["HABITAT_NO_WATER_NEARBY"] = False
    result["flag_habitat_reason"] = ""

    if df.empty:
        return result

    valid_mask = (
        df["decimalLatitude"].notna() & df["decimalLongitude"].notna()
    )

    if not valid_mask.any() or water_gdf.empty:
        result.loc[valid_mask, "HABITAT_NO_WATER_NEARBY"] = True
        result.loc[valid_mask, "flag_habitat_reason"] = (
            f"No water feature within {radius_m:.0f}m (IGN BDTOPO)"
        )
        return result

    points_gdf = gpd.GeoDataFrame(
        df[valid_mask],
        geometry=gpd.points_from_xy(
            df.loc[valid_mask, "decimalLongitude"],
            df.loc[valid_mask, "decimalLatitude"],
        ),
        crs="EPSG:4326",
    )

    # Reproject to Lambert-93 for metric buffer
    points_2154 = points_gdf.to_crs("EPSG:2154").copy()
    points_2154["geometry"] = points_2154.geometry.buffer(radius_m)

    water_2154 = water_gdf.to_crs("EPSG:2154").copy()
    water_2154["geometry"] = water_2154.geometry.apply(make_valid)

    joined = gpd.sjoin(
        points_2154,
        water_2154[["geometry"]],
        how="left",
        predicate="intersects",
    )
    has_water_idx = set(joined.loc[joined["index_right"].notna()].index)
    no_water_idx = set(points_gdf.index) - has_water_idx

    result.loc[list(no_water_idx), "HABITAT_NO_WATER_NEARBY"] = True
    result.loc[list(no_water_idx), "flag_habitat_reason"] = (
        f"No water feature within {radius_m:.0f}m (IGN BDTOPO)"
    )
    return result


def run_enrichment(
    df: pd.DataFrame,
    config: dict,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run the full IGN enrichment pipeline.

    Checks ``config["enrichment"]["enabled"]`` and short-circuits immediately
    if enrichment is disabled. Otherwise fetches water bodies from the IGN WFS,
    flags occurrences without nearby water, and returns an enrichment report.

    Args:
        df: Quality-flagged occurrences (output of ``run_quality_checks()``).
        config: Pipeline configuration dict.
        output_path: Optional Parquet path to save the enriched DataFrame.

    Returns:
        Tuple of (enriched DataFrame, report dict). Report keys:
        ``tiles_fetched``, ``water_features_found``, ``flagged_no_water``,
        ``flagged_pct``, ``radius_m``. Returns ``(df, {})`` when disabled.
    """
    cfg = config.get("enrichment", {})
    if not cfg.get("enabled", False):
        logger.info("Enrichissement désactivé (enrichment.enabled=false)")
        return df, {}

    radius_m: float = cfg.get("habitat_radius_m", 500)

    logger.info("Enrichissement IGN : récupération des cours d'eau (BDTOPO WFS)")
    water_gdf = fetch_all_water(df, config)
    logger.info("Enrichissement IGN : %d entités eau récupérées", len(water_gdf))

    enriched_df = flag_no_water_nearby(df, water_gdf, radius_m)

    n_flagged = int(enriched_df["HABITAT_NO_WATER_NEARBY"].sum())
    n_total = len(enriched_df)

    lat = df["decimalLatitude"].dropna()
    lon = df["decimalLongitude"].dropna()
    if not lat.empty and not lon.empty:
        padding = 0.1
        bbox = {
            "min_lat": float(lat.min()) - padding,
            "max_lat": float(lat.max()) + padding,
            "min_lon": float(lon.min()) - padding,
            "max_lon": float(lon.max()) + padding,
        }
        n_tiles = len(build_tiles(bbox, cfg["tile_size_deg"]))
    else:
        n_tiles = 0

    layers = cfg.get("layers", [])
    ce_layer = layers[0] if len(layers) > 0 else ""
    surf_layer = layers[1] if len(layers) > 1 else ""
    if not water_gdf.empty and "layer" in water_gdf.columns:
        layer_counts = water_gdf["layer"].value_counts()
        n_cours_eau = int(layer_counts.get(ce_layer, 0))
        n_surfaces = int(layer_counts.get(surf_layer, 0))
    else:
        n_cours_eau = 0
        n_surfaces = 0

    report = {
        "tiles_fetched": n_tiles,
        "water_features_cours_eau": n_cours_eau,
        "water_features_surfaces": n_surfaces,
        "water_features_total": len(water_gdf),
        "flagged_no_water": n_flagged,
        "flagged_pct": round(n_flagged / n_total * 100, 1) if n_total else 0.0,
        "radius_m": radius_m,
    }

    logger.info(
        "Enrichissement complet : %d/%d occurrences sans eau à %.0fm",
        n_flagged, n_total, radius_m,
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        enriched_df.to_parquet(output_path, index=False)
        logger.info("Données enrichies sauvegardées : %s", output_path)

    return enriched_df, report


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _fetch_single_layer(bbox: dict, cfg: dict, layer: str) -> gpd.GeoDataFrame:
    """Fetch one WFS layer for a tile with one retry on failure.

    Returns a GeoDataFrame with ``featureId``, ``layer``, and ``geometry``
    columns. Returns an empty GeoDataFrame on persistent failure.
    """
    url = cfg["wfs_url"]
    timeout = cfg["wfs_timeout"]
    params = _build_wfs_params(bbox, layer)

    data: dict | None = None
    for attempt in range(2):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            break
        except (requests.exceptions.RequestException, ValueError) as exc:
            if attempt == 0:
                logger.warning(
                    "WFS request failed for %s (attempt 1), retrying : %s", layer, exc
                )
                time.sleep(_RETRY_SLEEP)
            else:
                logger.error(
                    "WFS request failed for %s after retry : %s", layer, exc
                )
                return _empty_water_gdf()

    gdf = _parse_wfs_response(data or {})
    if not gdf.empty:
        gdf["layer"] = layer
    return gdf


def _build_wfs_params(bbox: dict, layer: str) -> dict:
    bbox_str = (
        f"{bbox['min_lon']},{bbox['min_lat']},"
        f"{bbox['max_lon']},{bbox['max_lat']},"
        "EPSG:4326"
    )
    return {
        "SERVICE": "WFS",
        "VERSION": "2.0.0",
        "REQUEST": "GetFeature",
        "TYPENAMES": layer,
        "OUTPUTFORMAT": "application/json",
        "COUNT": "1000",
        "BBOX": bbox_str,
    }


def _parse_wfs_response(data: dict) -> gpd.GeoDataFrame:
    features = data.get("features", [])
    if not features:
        return _empty_water_gdf()

    geometries: list = []
    feature_ids: list[str] = []

    for i, feat in enumerate(features):
        geom_dict = feat.get("geometry")
        if not geom_dict:
            continue
        feature_id = str(feat.get("id", f"feature_{i}"))
        try:
            geom = shape(geom_dict)
        except Exception as exc:
            logger.debug("Géométrie WFS ignorée (id=%s) : %s", feature_id, exc)
            continue
        geometries.append(make_valid(geom))
        feature_ids.append(feature_id)

    if not geometries:
        return _empty_water_gdf()

    return gpd.GeoDataFrame(
        {"featureId": feature_ids},
        geometry=geometries,
        crs="EPSG:4326",
    )


def _empty_water_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"featureId": pd.Series([], dtype=str)},
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
    )
