import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — must come before pyplot import
import matplotlib.pyplot as plt
import folium
import folium.plugins
import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_SHAPEFILE = _PROJECT_ROOT / "data" / "shapefiles" / "departements-france.geojson"
_FRANCE_CENTER = [46.2, 2.2]
_FRANCE_ZOOM = 6


def render_density_map(
    df: pd.DataFrame,
    output_path: Path,
    shapefile_path: Path | None = None,
) -> Path:
    """Render a choropleth map of occurrence density by French department.

    Counts occurrences per department via spatial join, then saves a static
    PNG using matplotlib/geopandas. No display window is opened.

    Args:
        df: DataFrame with ``decimalLatitude`` and ``decimalLongitude`` columns.
            Rows with NaN coordinates are silently dropped before rendering.
        output_path: Destination path for the PNG file.
            Parent directories are created automatically.
        shapefile_path: Path to the departments GeoJSON file. Defaults to
            ``data/shapefiles/departements-france.geojson`` relative to the
            project root.

    Returns:
        :class:`pathlib.Path` pointing to the created PNG file.

    Raises:
        FileNotFoundError: If the GeoJSON file does not exist.
    """
    shapefile_path = Path(shapefile_path) if shapefile_path else _DEFAULT_SHAPEFILE
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_df = _filter_valid_coords(df)
    depts_gdf = _load_departments(shapefile_path)
    counts_gdf = _count_by_department(valid_df, depts_gdf)
    _save_choropleth(counts_gdf, output_path)

    logger.info(
        "Carte choroplèthe créée : %s (%d occurrences, %d départements)",
        output_path,
        len(valid_df),
        len(counts_gdf),
    )
    return output_path


def render_water_heatmap(
    df: pd.DataFrame,
    water_gdf: gpd.GeoDataFrame,
    output_path: Path,
) -> Path:
    """Render an interactive folium map overlaying occurrences and water bodies.

    Two named layers are added so that the layer control panel acts as a
    legend:

    - **Occurrences** — HeatMap of Odonate observation points.
    - **Cours d'eau BD TOPO IGN** — GeoJson of IGN water-body geometries
      drawn in blue (#1a6eb5), weight=1, opacity=0.5.

    Rows with NaN coordinates are silently dropped before rendering.

    Args:
        df: DataFrame with ``decimalLatitude`` and ``decimalLongitude`` columns.
        water_gdf: GeoDataFrame of water bodies (EPSG:4326 or any CRS).
        output_path: Destination path for the HTML file.
            Parent directories are created automatically.

    Returns:
        :class:`pathlib.Path` pointing to the created HTML file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_df = _filter_valid_coords(df)
    heat_data = list(zip(
        valid_df["decimalLatitude"].tolist(),
        valid_df["decimalLongitude"].tolist(),
    ))

    m = folium.Map(location=_FRANCE_CENTER, zoom_start=_FRANCE_ZOOM)

    occ_group = folium.FeatureGroup(name="Occurrences").add_to(m)
    folium.plugins.HeatMap(heat_data).add_to(occ_group)

    water_group = folium.FeatureGroup(name="Cours d'eau BD TOPO IGN").add_to(m)
    if not water_gdf.empty:
        folium.GeoJson(
            water_gdf.to_json(),
            style_function=lambda x: {
                "color": "#1a6eb5",
                "weight": 1,
                "opacity": 0.5,
                "fillOpacity": 0,
            },
        ).add_to(water_group)

    folium.LayerControl().add_to(m)
    m.save(str(output_path))

    logger.info(
        "Heatmap eau+occurrences créée : %s (%d points, %d tronçons)",
        output_path,
        len(valid_df),
        len(water_gdf),
    )
    return output_path


def render_water_flag_choropleth(
    df: pd.DataFrame,
    output_path: Path,
    shapefile_path: Path | None = None,
) -> Path:
    """Render a choropleth map of HABITAT_NO_WATER_NEARBY flag rate by department.

    For each department, computes the percentage of occurrences flagged as
    ``HABITAT_NO_WATER_NEARBY``. Departments with no occurrences are drawn in
    light grey. The map is reprojected to EPSG:2154 (Lambert-93) before saving.

    Args:
        df: Enriched DataFrame with ``decimalLatitude``, ``decimalLongitude``,
            and (optionally) ``HABITAT_NO_WATER_NEARBY`` boolean column.
            Rows with NaN coordinates are silently dropped. If the flag column
            is absent, all occurrences are treated as not flagged.
        output_path: Destination path for the PNG file.
            Parent directories are created automatically.
        shapefile_path: Path to the departments GeoJSON file. Defaults to
            ``data/shapefiles/departements-france.geojson``.

    Returns:
        :class:`pathlib.Path` pointing to the created PNG file.

    Raises:
        FileNotFoundError: If the GeoJSON file does not exist.
    """
    shapefile_path = Path(shapefile_path) if shapefile_path else _DEFAULT_SHAPEFILE
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    depts_gdf = _load_departments(shapefile_path)
    stats_gdf = _flag_pct_by_department(df, depts_gdf)
    _save_water_flag_choropleth(stats_gdf, output_path)

    n_flagged_depts = int((stats_gdf["total"] > 0).sum())
    logger.info(
        "Carte choroplèthe HABITAT créée : %s (%d départements avec données)",
        output_path,
        n_flagged_depts,
    )
    return output_path


def render_heatmap(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Render an interactive heatmap of occurrence density using folium.

    Saves an HTML file with a Leaflet/folium map centered on France, with a
    HeatMap layer built from ``decimalLatitude``/``decimalLongitude`` columns.
    Rows with NaN coordinates are silently dropped before rendering.

    Args:
        df: DataFrame with ``decimalLatitude`` and ``decimalLongitude`` columns.
        output_path: Destination path for the HTML file.
            Parent directories are created automatically.

    Returns:
        :class:`pathlib.Path` pointing to the created HTML file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_df = _filter_valid_coords(df)

    heat_data = list(zip(
        valid_df["decimalLatitude"].tolist(),
        valid_df["decimalLongitude"].tolist(),
    ))

    m = folium.Map(location=_FRANCE_CENTER, zoom_start=_FRANCE_ZOOM)
    folium.plugins.HeatMap(heat_data).add_to(m)
    m.save(str(output_path))

    logger.info(
        "Heatmap interactive créée : %s (%d points)",
        output_path,
        len(valid_df),
    )
    return output_path


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _filter_valid_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows where both latitude and longitude are non-NaN."""
    mask = df["decimalLatitude"].notna() & df["decimalLongitude"].notna()
    return df[mask].copy()


def _load_departments(path: Path) -> gpd.GeoDataFrame:
    """Load the departments GeoJSON file.

    Raises:
        FileNotFoundError: If *path* does not exist, with a hint on where to
            download the file.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier GeoJSON des départements introuvable : {path}\n"
            "Téléchargez-le depuis : "
            "https://github.com/gregoiredavid/france-geojson "
            "(fichier : departements-version-simplifiee.geojson)"
        )
    return gpd.read_file(path)


def _count_by_department(
    df: pd.DataFrame,
    depts_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Spatial join of points to departments and count occurrences per department."""
    points_gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["decimalLongitude"], df["decimalLatitude"]),
        crs="EPSG:4326",
    )
    if depts_gdf.crs != points_gdf.crs:
        depts_gdf = depts_gdf.to_crs(points_gdf.crs)

    joined = gpd.sjoin(points_gdf, depts_gdf[["geometry"]], how="left", predicate="within")
    counts = joined["index_right"].value_counts().rename("occurrences")

    result = depts_gdf.copy()
    result["occurrences"] = result.index.map(counts).fillna(0).astype(int)
    return result


def _save_choropleth(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """Plot a choropleth map and save it as a PNG. Does not open a display window."""
    fig, ax = plt.subplots(figsize=(10, 12))
    gdf.plot(
        column="occurrences",
        ax=ax,
        legend=True,
        cmap="YlOrRd",
        edgecolor="white",
        linewidth=0.5,
        legend_kwds={"label": "Nombre d'occurrences"},
    )
    ax.set_title("Densité des observations d'Odonates par département (France)", pad=12)
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _flag_pct_by_department(
    df: pd.DataFrame,
    depts_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Compute HABITAT_NO_WATER_NEARBY flag rate per department.

    Returns a copy of *depts_gdf* with three extra columns:
    ``total`` (int), ``n_flagged`` (int), ``pct_flagged`` (float, NaN when
    no occurrences fall in the department).
    """
    result = depts_gdf.copy()
    result["total"] = 0
    result["n_flagged"] = 0
    result["pct_flagged"] = float("nan")

    valid_df = _filter_valid_coords(df)
    if valid_df.empty:
        return result

    points_gdf = gpd.GeoDataFrame(
        valid_df,
        geometry=gpd.points_from_xy(
            valid_df["decimalLongitude"], valid_df["decimalLatitude"]
        ),
        crs="EPSG:4326",
    )
    depts_4326 = depts_gdf.to_crs("EPSG:4326") if depts_gdf.crs != points_gdf.crs else depts_gdf

    joined = gpd.sjoin(points_gdf, depts_4326[["geometry"]], how="left", predicate="within")

    total = joined["index_right"].value_counts().rename("total")
    result["total"] = result.index.map(total).fillna(0).astype(int)

    if "HABITAT_NO_WATER_NEARBY" in joined.columns:
        flagged = joined.loc[joined["HABITAT_NO_WATER_NEARBY"] == True, "index_right"]
        n_flagged = flagged.value_counts().rename("n_flagged")
        result["n_flagged"] = result.index.map(n_flagged).fillna(0).astype(int)

    has_data = result["total"] > 0
    result.loc[has_data, "pct_flagged"] = (
        result.loc[has_data, "n_flagged"] / result.loc[has_data, "total"] * 100
    )
    return result


def _save_water_flag_choropleth(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """Plot the HABITAT_NO_WATER_NEARBY flag rate choropleth and save as PNG."""
    gdf_2154 = gdf.to_crs("EPSG:2154")
    fig, ax = plt.subplots(figsize=(10, 12))
    gdf_2154.plot(
        column="pct_flagged",
        ax=ax,
        legend=True,
        cmap="YlOrRd",
        edgecolor="white",
        linewidth=0.5,
        missing_kwds={"color": "lightgrey", "label": "Aucune donnée"},
        legend_kwds={"label": "%"},
    )
    ax.set_title(
        "% occurrences sans cours d'eau à 500m (BD TOPO IGN)",
        pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
