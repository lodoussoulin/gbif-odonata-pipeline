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
