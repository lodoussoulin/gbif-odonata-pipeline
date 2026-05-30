"""Tests pour mapping.py — cartes geopandas/folium."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from shapely.geometry import LineString

from odonata_pipeline.mapping import (
    _count_by_department,
    _filter_valid_coords,
    _flag_pct_by_department,
    _load_departments,
    render_density_map,
    render_heatmap,
    render_water_flag_choropleth,
    render_water_heatmap,
)


# ---------------------------------------------------------------------------
# Fixtures locales
# ---------------------------------------------------------------------------

@pytest.fixture()
def dept_geojson(tmp_path) -> Path:
    """GeoJSON minimal avec 2 polygons représentant des départements factices."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"code": "75", "nom": "Paris"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[2.2, 48.8], [2.4, 48.8], [2.4, 49.0], [2.2, 49.0], [2.2, 48.8]]],
                },
            },
            {
                "type": "Feature",
                "properties": {"code": "13", "nom": "Bouches-du-Rhône"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[5.0, 43.2], [5.5, 43.2], [5.5, 43.7], [5.0, 43.7], [5.0, 43.2]]],
                },
            },
        ],
    }
    path = tmp_path / "departements.geojson"
    path.write_text(json.dumps(geojson), encoding="utf-8")
    return path


@pytest.fixture()
def simple_points_df() -> pd.DataFrame:
    """DataFrame avec des points valides + une ligne à coordonnées NaN."""
    return pd.DataFrame({
        "gbifID": [1, 2, 3, 4],
        "species": ["Anax imperator"] * 4,
        "decimalLatitude":  [48.85, 48.90, 43.30, None],
        "decimalLongitude": [2.30,  2.35,  5.20,  None],
    })


# ---------------------------------------------------------------------------
# 1. _filter_valid_coords
# ---------------------------------------------------------------------------

class TestFilterValidCoords:

    def test_removes_nan_lat(self, simple_points_df):
        result = _filter_valid_coords(simple_points_df)
        assert result["decimalLatitude"].notna().all()

    def test_removes_nan_lon(self, simple_points_df):
        result = _filter_valid_coords(simple_points_df)
        assert result["decimalLongitude"].notna().all()

    def test_correct_count_after_filter(self, simple_points_df):
        result = _filter_valid_coords(simple_points_df)
        assert len(result) == 3  # 1 ligne NaN supprimée

    def test_does_not_mutate_input(self, simple_points_df):
        original_len = len(simple_points_df)
        _filter_valid_coords(simple_points_df)
        assert len(simple_points_df) == original_len

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame({"decimalLatitude": [], "decimalLongitude": []})
        result = _filter_valid_coords(df)
        assert len(result) == 0

    def test_all_valid_unchanged(self):
        df = pd.DataFrame({"decimalLatitude": [48.8, 43.3], "decimalLongitude": [2.3, 5.2]})
        result = _filter_valid_coords(df)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# 2. _load_departments
# ---------------------------------------------------------------------------

class TestLoadDepartments:

    def test_returns_geodataframe(self, dept_geojson):
        gdf = _load_departments(dept_geojson)
        assert isinstance(gdf, gpd.GeoDataFrame)

    def test_correct_row_count(self, dept_geojson):
        gdf = _load_departments(dept_geojson)
        assert len(gdf) == 2

    def test_raises_file_not_found_if_missing(self, tmp_path):
        missing = tmp_path / "no_such_file.geojson"
        with pytest.raises(FileNotFoundError):
            _load_departments(missing)

    def test_error_message_contains_download_hint(self, tmp_path):
        missing = tmp_path / "no_such_file.geojson"
        with pytest.raises(FileNotFoundError, match="gregoiredavid"):
            _load_departments(missing)

    def test_error_message_contains_path(self, tmp_path):
        missing = tmp_path / "no_such_file.geojson"
        with pytest.raises(FileNotFoundError, match="no_such_file"):
            _load_departments(missing)


# ---------------------------------------------------------------------------
# 3. _count_by_department
# ---------------------------------------------------------------------------

class TestCountByDepartment:

    def test_returns_geodataframe(self, simple_points_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        valid = _filter_valid_coords(simple_points_df)
        result = _count_by_department(valid, depts)
        assert isinstance(result, gpd.GeoDataFrame)

    def test_has_occurrences_column(self, simple_points_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        valid = _filter_valid_coords(simple_points_df)
        result = _count_by_department(valid, depts)
        assert "occurrences" in result.columns

    def test_occurrences_are_integers(self, simple_points_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        valid = _filter_valid_coords(simple_points_df)
        result = _count_by_department(valid, depts)
        assert result["occurrences"].dtype in ("int32", "int64")

    def test_paris_dept_has_correct_count(self, simple_points_df, dept_geojson):
        """Les 2 points Paris tombent dans le polygone Paris du fixture."""
        depts = _load_departments(dept_geojson)
        valid = _filter_valid_coords(simple_points_df)
        result = _count_by_department(valid, depts)
        paris_row = result[result["nom"] == "Paris"]
        assert paris_row["occurrences"].iloc[0] == 2

    def test_zero_for_empty_dept(self, dept_geojson):
        """Un département sans points reçoit occurrences=0."""
        df = pd.DataFrame({
            "decimalLatitude": [48.85],
            "decimalLongitude": [2.30],
        })
        depts = _load_departments(dept_geojson)
        result = _count_by_department(df, depts)
        bdr_row = result[result["nom"] == "Bouches-du-Rhône"]
        assert bdr_row["occurrences"].iloc[0] == 0

    def test_no_negative_counts(self, simple_points_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        valid = _filter_valid_coords(simple_points_df)
        result = _count_by_department(valid, depts)
        assert (result["occurrences"] >= 0).all()

    def test_row_count_equals_dept_count(self, simple_points_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        valid = _filter_valid_coords(simple_points_df)
        result = _count_by_department(valid, depts)
        assert len(result) == len(depts)


# ---------------------------------------------------------------------------
# 4. render_density_map
# ---------------------------------------------------------------------------

class TestRenderDensityMap:

    def test_returns_path(self, simple_points_df, dept_geojson, tmp_path):
        out = tmp_path / "maps" / "density.png"
        with patch("odonata_pipeline.mapping._save_choropleth"):
            result = render_density_map(simple_points_df, out, shapefile_path=dept_geojson)
        assert isinstance(result, Path)

    def test_returns_correct_path(self, simple_points_df, dept_geojson, tmp_path):
        out = tmp_path / "density.png"
        with patch("odonata_pipeline.mapping._save_choropleth"):
            result = render_density_map(simple_points_df, out, shapefile_path=dept_geojson)
        assert result == out

    def test_output_dir_created(self, simple_points_df, dept_geojson, tmp_path):
        out = tmp_path / "new_subdir" / "density.png"
        with patch("odonata_pipeline.mapping._save_choropleth"):
            render_density_map(simple_points_df, out, shapefile_path=dept_geojson)
        assert out.parent.is_dir()

    def test_save_choropleth_called_once(self, simple_points_df, dept_geojson, tmp_path):
        out = tmp_path / "density.png"
        with patch("odonata_pipeline.mapping._save_choropleth") as mock_save:
            render_density_map(simple_points_df, out, shapefile_path=dept_geojson)
        mock_save.assert_called_once()

    def test_raises_when_shapefile_missing(self, simple_points_df, tmp_path):
        missing = tmp_path / "no_file.geojson"
        out = tmp_path / "density.png"
        with pytest.raises(FileNotFoundError):
            render_density_map(simple_points_df, out, shapefile_path=missing)

    def test_nan_coords_filtered_before_render(self, dept_geojson, tmp_path):
        df = pd.DataFrame({
            "decimalLatitude": [48.85, None],
            "decimalLongitude": [2.30, None],
        })
        out = tmp_path / "density.png"
        with patch("odonata_pipeline.mapping._save_choropleth") as mock_save:
            render_density_map(df, out, shapefile_path=dept_geojson)
        # _save_choropleth doit être appelé (pas de crash sur les NaN)
        mock_save.assert_called_once()

    def test_all_nan_coords_does_not_crash(self, dept_geojson, tmp_path):
        df = pd.DataFrame({
            "decimalLatitude": [None, None],
            "decimalLongitude": [None, None],
        })
        out = tmp_path / "density.png"
        with patch("odonata_pipeline.mapping._save_choropleth"):
            render_density_map(df, out, shapefile_path=dept_geojson)


# ---------------------------------------------------------------------------
# 5. render_heatmap
# ---------------------------------------------------------------------------

class TestRenderHeatmap:

    def test_returns_path(self, simple_points_df, tmp_path):
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_map.return_value = MagicMock()
            with patch("folium.plugins.HeatMap"):
                result = render_heatmap(simple_points_df, out)
        assert isinstance(result, Path)

    def test_returns_correct_path(self, simple_points_df, tmp_path):
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_map.return_value = MagicMock()
            with patch("folium.plugins.HeatMap"):
                result = render_heatmap(simple_points_df, out)
        assert result == out

    def test_output_dir_created(self, simple_points_df, tmp_path):
        out = tmp_path / "maps" / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_map.return_value = MagicMock()
            with patch("folium.plugins.HeatMap"):
                render_heatmap(simple_points_df, out)
        assert out.parent.is_dir()

    def test_folium_map_centered_on_france(self, simple_points_df, tmp_path):
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_map.return_value = MagicMock()
            with patch("folium.plugins.HeatMap"):
                render_heatmap(simple_points_df, out)
        call_kwargs = mock_map.call_args
        location = call_kwargs[1]["location"] if call_kwargs[1] else call_kwargs[0][0]
        assert location == [46.2, 2.2]

    def test_heatmap_plugin_added(self, simple_points_df, tmp_path):
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_instance = MagicMock()
            mock_map.return_value = mock_instance
            with patch("folium.plugins.HeatMap") as mock_heat:
                mock_heat.return_value = MagicMock()
                render_heatmap(simple_points_df, out)
        mock_heat.assert_called_once()

    def test_nan_coords_excluded_from_heatmap(self, tmp_path):
        df = pd.DataFrame({
            "decimalLatitude": [48.85, None],
            "decimalLongitude": [2.30, None],
        })
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_map.return_value = MagicMock()
            with patch("folium.plugins.HeatMap") as mock_heat:
                mock_heat.return_value = MagicMock()
                render_heatmap(df, out)
        heat_data = mock_heat.call_args[0][0]
        assert len(heat_data) == 1
        assert None not in heat_data[0]

    def test_all_nan_coords_does_not_crash(self, tmp_path):
        df = pd.DataFrame({
            "decimalLatitude": [None],
            "decimalLongitude": [None],
        })
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_map.return_value = MagicMock()
            with patch("folium.plugins.HeatMap"):
                render_heatmap(df, out)

    def test_map_saved_to_output_path(self, simple_points_df, tmp_path):
        out = tmp_path / "heatmap.html"
        with patch("folium.Map") as mock_map:
            mock_instance = MagicMock()
            mock_map.return_value = mock_instance
            with patch("folium.plugins.HeatMap"):
                render_heatmap(simple_points_df, out)
        mock_instance.save.assert_called_once_with(str(out))


# ---------------------------------------------------------------------------
# 6. render_water_heatmap
# ---------------------------------------------------------------------------

@pytest.fixture()
def water_gdf_lines() -> gpd.GeoDataFrame:
    """GeoDataFrame minimal avec un tronçon de cours d'eau près de Paris."""
    line = LineString([(2.29, 48.85), (2.30, 48.86), (2.31, 48.87)])
    return gpd.GeoDataFrame(
        {"featureId": ["cours_d_eau.1"]},
        geometry=[line],
        crs="EPSG:4326",
    )


@pytest.fixture()
def enriched_df() -> pd.DataFrame:
    """DataFrame avec colonne HABITAT_NO_WATER_NEARBY."""
    return pd.DataFrame({
        "gbifID": [1, 2, 3],
        "species": ["Anax imperator"] * 3,
        "decimalLatitude":  [48.86, 48.90, 43.30],
        "decimalLongitude": [2.30,  2.35,  5.20],
        "HABITAT_NO_WATER_NEARBY": [False, True, True],
    })


def _mock_folium_map():
    """Retourne un context manager qui patche folium.Map + plugins + GeoJson."""
    return patch.multiple(
        "folium",
        Map=MagicMock(return_value=MagicMock()),
        FeatureGroup=MagicMock(return_value=MagicMock()),
        GeoJson=MagicMock(return_value=MagicMock()),
        LayerControl=MagicMock(return_value=MagicMock()),
    )


class TestRenderWaterHeatmap:

    def test_returns_path(self, enriched_df, water_gdf_lines, tmp_path):
        out = tmp_path / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson", return_value=MagicMock()):
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            result = render_water_heatmap(enriched_df, water_gdf_lines, out)
        assert isinstance(result, Path)

    def test_returns_correct_path(self, enriched_df, water_gdf_lines, tmp_path):
        out = tmp_path / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson", return_value=MagicMock()):
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            result = render_water_heatmap(enriched_df, water_gdf_lines, out)
        assert result == out

    def test_output_dir_created(self, enriched_df, water_gdf_lines, tmp_path):
        out = tmp_path / "maps" / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson", return_value=MagicMock()):
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            render_water_heatmap(enriched_df, water_gdf_lines, out)
        assert out.parent.is_dir()

    def test_map_saved_to_output_path(self, enriched_df, water_gdf_lines, tmp_path):
        out = tmp_path / "water_heatmap.html"
        mock_m = MagicMock()
        with patch("folium.Map", return_value=mock_m):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson", return_value=MagicMock()):
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            render_water_heatmap(enriched_df, water_gdf_lines, out)
        mock_m.save.assert_called_once_with(str(out))

    def test_heatmap_layer_added(self, enriched_df, water_gdf_lines, tmp_path):
        out = tmp_path / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap") as mock_heat:
                    mock_heat.return_value = MagicMock()
                    with patch("folium.GeoJson", return_value=MagicMock()):
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            render_water_heatmap(enriched_df, water_gdf_lines, out)
        mock_heat.assert_called_once()

    def test_geojson_layer_added_when_water_present(self, enriched_df, water_gdf_lines, tmp_path):
        out = tmp_path / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson") as mock_geojson:
                        mock_geojson.return_value = MagicMock()
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            render_water_heatmap(enriched_df, water_gdf_lines, out)
        mock_geojson.assert_called_once()

    def test_empty_df_does_not_crash(self, water_gdf_lines, tmp_path):
        empty = pd.DataFrame({
            "decimalLatitude": pd.Series([], dtype=float),
            "decimalLongitude": pd.Series([], dtype=float),
        })
        out = tmp_path / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson", return_value=MagicMock()):
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            render_water_heatmap(empty, water_gdf_lines, out)

    def test_empty_water_gdf_does_not_crash(self, enriched_df, tmp_path):
        empty_water = gpd.GeoDataFrame(
            {"featureId": pd.Series([], dtype=str)},
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        )
        out = tmp_path / "water_heatmap.html"
        with patch("folium.Map", return_value=MagicMock()):
            with patch("folium.FeatureGroup", return_value=MagicMock()):
                with patch("folium.plugins.HeatMap", return_value=MagicMock()):
                    with patch("folium.GeoJson") as mock_geojson:
                        with patch("folium.LayerControl", return_value=MagicMock()):
                            render_water_heatmap(enriched_df, empty_water, out)
        mock_geojson.assert_not_called()


# ---------------------------------------------------------------------------
# 7. render_water_flag_choropleth + _flag_pct_by_department
# ---------------------------------------------------------------------------

class TestFlagPctByDepartment:

    def test_has_required_columns(self, enriched_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        result = _flag_pct_by_department(enriched_df, depts)
        assert {"total", "n_flagged", "pct_flagged"}.issubset(result.columns)

    def test_total_matches_occurrences_per_dept(self, enriched_df, dept_geojson):
        depts = _load_departments(dept_geojson)
        result = _flag_pct_by_department(enriched_df, depts)
        assert result["total"].sum() == len(enriched_df)

    def test_pct_nan_for_dept_without_occurrences(self, dept_geojson):
        """Un département sans observation a pct_flagged=NaN."""
        df = pd.DataFrame({
            "decimalLatitude": [48.86],
            "decimalLongitude": [2.30],
            "HABITAT_NO_WATER_NEARBY": [True],
        })
        depts = _load_departments(dept_geojson)
        result = _flag_pct_by_department(df, depts)
        bdr_row = result[result["nom"] == "Bouches-du-Rhône"]
        import math
        assert math.isnan(bdr_row["pct_flagged"].iloc[0])

    def test_missing_flag_column_treated_as_zero(self, dept_geojson):
        """Colonne HABITAT_NO_WATER_NEARBY absente → n_flagged=0, pct_flagged=0."""
        df = pd.DataFrame({
            "decimalLatitude": [48.86, 48.90],
            "decimalLongitude": [2.30,  2.35],
        })
        depts = _load_departments(dept_geojson)
        result = _flag_pct_by_department(df, depts)
        paris = result[result["nom"] == "Paris"]
        assert paris["n_flagged"].iloc[0] == 0

    def test_empty_df_returns_all_nan_pct(self, dept_geojson):
        depts = _load_departments(dept_geojson)
        result = _flag_pct_by_department(pd.DataFrame({
            "decimalLatitude": pd.Series([], dtype=float),
            "decimalLongitude": pd.Series([], dtype=float),
        }), depts)
        assert result["pct_flagged"].isna().all()


class TestRenderWaterFlagChoropleth:

    def test_returns_path(self, enriched_df, dept_geojson, tmp_path):
        out = tmp_path / "water_flag.png"
        with patch("odonata_pipeline.mapping._save_water_flag_choropleth"):
            result = render_water_flag_choropleth(enriched_df, out, shapefile_path=dept_geojson)
        assert isinstance(result, Path)

    def test_returns_correct_path(self, enriched_df, dept_geojson, tmp_path):
        out = tmp_path / "water_flag.png"
        with patch("odonata_pipeline.mapping._save_water_flag_choropleth"):
            result = render_water_flag_choropleth(enriched_df, out, shapefile_path=dept_geojson)
        assert result == out

    def test_output_dir_created(self, enriched_df, dept_geojson, tmp_path):
        out = tmp_path / "maps" / "water_flag.png"
        with patch("odonata_pipeline.mapping._save_water_flag_choropleth"):
            render_water_flag_choropleth(enriched_df, out, shapefile_path=dept_geojson)
        assert out.parent.is_dir()

    def test_save_called_once(self, enriched_df, dept_geojson, tmp_path):
        out = tmp_path / "water_flag.png"
        with patch("odonata_pipeline.mapping._save_water_flag_choropleth") as mock_save:
            render_water_flag_choropleth(enriched_df, out, shapefile_path=dept_geojson)
        mock_save.assert_called_once()

    def test_empty_df_does_not_crash(self, dept_geojson, tmp_path):
        empty = pd.DataFrame({
            "decimalLatitude": pd.Series([], dtype=float),
            "decimalLongitude": pd.Series([], dtype=float),
        })
        out = tmp_path / "water_flag.png"
        with patch("odonata_pipeline.mapping._save_water_flag_choropleth"):
            render_water_flag_choropleth(empty, out, shapefile_path=dept_geojson)

    def test_missing_flag_column_does_not_crash(self, dept_geojson, tmp_path):
        """La colonne HABITAT_NO_WATER_NEARBY peut être absente."""
        df = pd.DataFrame({
            "decimalLatitude": [48.86],
            "decimalLongitude": [2.30],
        })
        out = tmp_path / "water_flag.png"
        with patch("odonata_pipeline.mapping._save_water_flag_choropleth"):
            render_water_flag_choropleth(df, out, shapefile_path=dept_geojson)

    def test_raises_when_shapefile_missing(self, enriched_df, tmp_path):
        out = tmp_path / "water_flag.png"
        with pytest.raises(FileNotFoundError):
            render_water_flag_choropleth(enriched_df, out, shapefile_path=tmp_path / "no.geojson")
