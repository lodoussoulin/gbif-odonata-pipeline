"""Tests pour enrich.py — enrichissement spatial IGN BDTOPO.

Les 6 cas obligatoires de CLAUDE.md §9 :
  1. occurrence proche eau → pas flaggée
  2. occurrence loin eau → flaggée
  3. géométrie invalide → ne plante pas
  4. enrichment disabled → df retourné intact
  5. bbox découpée en N tuiles → N appels fetch_water_bodies
  6. déduplication featureId → pas de doublon dans water_gdf
"""
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import Polygon

from odonata_pipeline.enrich import (
    build_tiles,
    fetch_all_water,
    fetch_water_bodies,
    flag_no_water_nearby,
    run_enrichment,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def enrichment_config() -> dict:
    return {
        "enrichment": {
            "enabled": True,
            "wfs_url": "https://data.geopf.fr/wfs/ows",
            "layers": [
                "BDTOPO_V3:cours_d_eau",
                "BDTOPO_V3:surface_hydrographique",
            ],
            "habitat_radius_m": 500,
            "tile_size_deg": 1.0,
            "wfs_timeout": 30,
            "wfs_sleep": 0.0,  # no sleep in tests
        }
    }


@pytest.fixture()
def minimal_wfs_response() -> MagicMock:
    """Mock requests.get response — GeoJSON FeatureCollection with 1 LineString."""
    m = MagicMock()
    m.json.return_value = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "cours_d_eau.1001",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [2.290, 48.850],
                        [2.295, 48.855],
                        [2.300, 48.860],
                        [2.305, 48.865],
                        [2.310, 48.870],
                    ],
                },
                "properties": {"nom_officiel": "Rivière test"},
            }
        ],
    }
    return m


@pytest.fixture()
def surface_wfs_response() -> MagicMock:
    """Mock requests.get response — GeoJSON FeatureCollection with 1 Polygon (surface hydro)."""
    m = MagicMock()
    m.json.return_value = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "surface_hydrographique.2001",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[2.28, 48.84], [2.32, 48.84],
                                     [2.32, 48.88], [2.28, 48.88],
                                     [2.28, 48.84]]],
                },
                "properties": {"nature": "Lac"},
            }
        ],
    }
    return m


@pytest.fixture()
def empty_wfs_response() -> MagicMock:
    """Mock requests.get response — empty FeatureCollection."""
    m = MagicMock()
    m.json.return_value = {"type": "FeatureCollection", "features": []}
    return m


@pytest.fixture()
def water_gdf_mock() -> gpd.GeoDataFrame:
    """GeoDataFrame with three water geometries:
    - close: polygon near (48.86, 2.30) — Paris area
    - far: polygon near (43.30, 5.40) — Marseille area
    - invalid: self-intersecting bowtie polygon (must survive make_valid)
    """
    close_poly = Polygon([
        (2.28, 48.84), (2.32, 48.84),
        (2.32, 48.88), (2.28, 48.88),
        (2.28, 48.84),
    ])
    far_poly = Polygon([
        (5.30, 43.20), (5.50, 43.20),
        (5.50, 43.40), (5.30, 43.40),
        (5.30, 43.20),
    ])
    invalid_poly = Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])  # bowtie

    return gpd.GeoDataFrame(
        {"featureId": ["cours_d_eau.1001", "cours_d_eau.1002", "cours_d_eau.1003"]},
        geometry=[close_poly, far_poly, invalid_poly],
        crs="EPSG:4326",
    )


@pytest.fixture()
def points_df() -> pd.DataFrame:
    """Three occurrences: close to water, far from water, NaN coords."""
    return pd.DataFrame({
        "gbifID": [1, 2, 3],
        "species": ["Anax imperator"] * 3,
        "decimalLatitude":  [48.86, 45.00, None],
        "decimalLongitude": [2.30,  1.00,  None],
    })


# ---------------------------------------------------------------------------
# 1. build_tiles
# ---------------------------------------------------------------------------

class TestBuildTiles:

    def test_single_tile_for_small_bbox(self):
        bbox = {"min_lat": 48.0, "max_lat": 48.5, "min_lon": 2.0, "max_lon": 2.5}
        tiles = build_tiles(bbox, tile_size_deg=1.0)
        assert len(tiles) == 1

    def test_four_tiles_for_2x2_bbox(self):
        bbox = {"min_lat": 48.0, "max_lat": 50.0, "min_lon": 2.0, "max_lon": 4.0}
        tiles = build_tiles(bbox, tile_size_deg=1.0)
        assert len(tiles) == 4

    def test_tile_has_required_keys(self):
        bbox = {"min_lat": 48.0, "max_lat": 49.0, "min_lon": 2.0, "max_lon": 3.0}
        tile = build_tiles(bbox, tile_size_deg=1.0)[0]
        assert set(tile.keys()) == {"min_lat", "max_lat", "min_lon", "max_lon"}

    def test_last_tile_clamped_to_bbox_max(self):
        bbox = {"min_lat": 48.0, "max_lat": 49.5, "min_lon": 2.0, "max_lon": 3.0}
        tiles = build_tiles(bbox, tile_size_deg=1.0)
        assert tiles[-1]["max_lat"] == 49.5

    def test_nine_tiles_for_3x3_bbox(self):
        bbox = {"min_lat": 41.0, "max_lat": 44.0, "min_lon": 0.0, "max_lon": 3.0}
        tiles = build_tiles(bbox, tile_size_deg=1.0)
        assert len(tiles) == 9

    def test_tiles_cover_full_bbox(self):
        bbox = {"min_lat": 48.0, "max_lat": 50.0, "min_lon": 2.0, "max_lon": 4.0}
        tiles = build_tiles(bbox, tile_size_deg=1.0)
        assert min(t["min_lat"] for t in tiles) == bbox["min_lat"]
        assert max(t["max_lat"] for t in tiles) == bbox["max_lat"]
        assert min(t["min_lon"] for t in tiles) == bbox["min_lon"]
        assert max(t["max_lon"] for t in tiles) == bbox["max_lon"]


# ---------------------------------------------------------------------------
# 2. fetch_water_bodies
# ---------------------------------------------------------------------------

class TestFetchWaterBodies:
    """Tests de fetch_water_bodies avec 2 couches (une réponse mock par couche)."""

    def test_returns_geodataframe(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=[minimal_wfs_response, empty_wfs_response]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert isinstance(result, gpd.GeoDataFrame)

    def test_returns_crs_wgs84(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=[minimal_wfs_response, empty_wfs_response]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert result.crs.to_epsg() == 4326

    def test_has_feature_id_column(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=[minimal_wfs_response, empty_wfs_response]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert "featureId" in result.columns

    def test_linestring_parsed_from_wfs(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=[minimal_wfs_response, empty_wfs_response]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert len(result) == 1
        assert result.geometry.iloc[0].geom_type == "LineString"

    def test_uses_get_not_post(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        """requests.get est appelé N_layers fois (une par couche), jamais requests.post."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        n_layers = len(enrichment_config["enrichment"]["layers"])
        with patch("requests.get", side_effect=[minimal_wfs_response, empty_wfs_response]) as mock_get:
            with patch("requests.post") as mock_post:
                fetch_water_bodies(bbox, enrichment_config)
        assert mock_get.call_count == n_layers
        mock_post.assert_not_called()

    def test_request_includes_wfs_service_param(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        """Le premier appel cible la première couche de la config."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=[minimal_wfs_response, empty_wfs_response]) as mock_get:
            fetch_water_bodies(bbox, enrichment_config)
        first_call_kwargs = mock_get.call_args_list[0][1]
        assert first_call_kwargs["params"]["SERVICE"] == "WFS"
        assert first_call_kwargs["params"]["TYPENAMES"] == enrichment_config["enrichment"]["layers"][0]

    def test_network_failure_all_layers_returns_empty(self, enrichment_config):
        """Échec réseau sur toutes les couches → GeoDataFrame vide."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=requests.exceptions.ConnectionError("timeout")):
            with patch("time.sleep"):
                result = fetch_water_bodies(bbox, enrichment_config)
        assert result.empty

    def test_retry_on_first_failure(self, enrichment_config, minimal_wfs_response, empty_wfs_response):
        """Échec attempt 1 couche 1, succès attempt 2 → données présentes."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", side_effect=[
            requests.exceptions.ConnectionError("first"),
            minimal_wfs_response,   # retry réussit pour couche 1
            empty_wfs_response,     # couche 2 réussit (vide)
        ]):
            with patch("time.sleep"):
                result = fetch_water_bodies(bbox, enrichment_config)
        assert len(result) == 1

    def test_empty_all_layers_returns_empty(self, enrichment_config, empty_wfs_response):
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("requests.get", return_value=empty_wfs_response):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert result.empty


# ---------------------------------------------------------------------------
# 2b. fetch_water_bodies — comportement multi-couche
# ---------------------------------------------------------------------------

class TestFetchWaterBodiesMultiLayer:
    """Tests ciblés sur la fusion/déduplication des deux couches IGN."""

    def _make_layer_gdf(self, feature_id: str, layer: str) -> gpd.GeoDataFrame:
        from shapely.geometry import LineString
        geom = LineString([(2.29, 48.85), (2.31, 48.87)])
        gdf = gpd.GeoDataFrame(
            {"featureId": [feature_id]},
            geometry=[geom],
            crs="EPSG:4326",
        )
        gdf["layer"] = layer
        return gdf

    def _empty(self) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(
            {"featureId": pd.Series([], dtype=str), "layer": pd.Series([], dtype=str)},
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        )

    def test_queries_each_layer_once(self, enrichment_config):
        """_fetch_single_layer est appelé une fois par couche."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("odonata_pipeline.enrich._fetch_single_layer", return_value=self._empty()) as mock_f:
            fetch_water_bodies(bbox, enrichment_config)
        assert mock_f.call_count == len(enrichment_config["enrichment"]["layers"])

    def test_features_from_both_layers_merged(self, enrichment_config):
        """Les entités des deux couches apparaissent dans le résultat fusionné."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        gdf_ce = self._make_layer_gdf("cours_d_eau.1001", "BDTOPO_V3:cours_d_eau")
        gdf_surf = self._make_layer_gdf("surface_hydro.2001", "BDTOPO_V3:surface_hydrographique")
        with patch("odonata_pipeline.enrich._fetch_single_layer", side_effect=[gdf_ce, gdf_surf]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert len(result) == 2
        assert set(result["featureId"]) == {"cours_d_eau.1001", "surface_hydro.2001"}

    def test_deduplication_across_layers(self, enrichment_config):
        """featureId identique sur les deux couches → une seule entrée dans le résultat."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        gdf1 = self._make_layer_gdf("feature.0001", "BDTOPO_V3:cours_d_eau")
        gdf2 = self._make_layer_gdf("feature.0001", "BDTOPO_V3:surface_hydrographique")
        with patch("odonata_pipeline.enrich._fetch_single_layer", side_effect=[gdf1, gdf2]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert len(result) == 1
        assert result["featureId"].duplicated().sum() == 0

    def test_empty_first_layer_does_not_prevent_second(self, enrichment_config):
        """Couche 1 vide → couche 2 toujours traitée."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        gdf_surf = self._make_layer_gdf("surface_hydro.2001", "BDTOPO_V3:surface_hydrographique")
        with patch("odonata_pipeline.enrich._fetch_single_layer", side_effect=[self._empty(), gdf_surf]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert len(result) == 1
        assert result["featureId"].iloc[0] == "surface_hydro.2001"

    def test_layer_column_present_in_result(self, enrichment_config):
        """Le GeoDataFrame résultant a bien une colonne 'layer'."""
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        gdf_ce = self._make_layer_gdf("cours_d_eau.1001", "BDTOPO_V3:cours_d_eau")
        with patch("odonata_pipeline.enrich._fetch_single_layer", side_effect=[gdf_ce, self._empty()]):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert "layer" in result.columns
        assert result["layer"].iloc[0] == "BDTOPO_V3:cours_d_eau"

    def test_both_layers_empty_returns_empty_gdf(self, enrichment_config):
        bbox = {"min_lat": 48.8, "max_lat": 48.9, "min_lon": 2.2, "max_lon": 2.4}
        with patch("odonata_pipeline.enrich._fetch_single_layer", return_value=self._empty()):
            result = fetch_water_bodies(bbox, enrichment_config)
        assert result.empty


# ---------------------------------------------------------------------------
# 3. fetch_all_water (cas 5 et 6 de CLAUDE.md §9)
# ---------------------------------------------------------------------------

class TestFetchAllWater:

    def _make_water_gdf(self, feature_id: str) -> gpd.GeoDataFrame:
        poly = Polygon([(2.0, 48.0), (2.1, 48.0), (2.1, 48.1), (2.0, 48.1)])
        return gpd.GeoDataFrame(
            {"featureId": [feature_id]},
            geometry=[poly],
            crs="EPSG:4326",
        )

    # Cas 5 : bbox découpée en N tuiles → N appels fetch_water_bodies
    def test_n_tiles_trigger_n_fetches(self, enrichment_config):
        """lat [48.4, 49.5] lon [2.4, 3.5] → padded [48.3-49.6]×[2.3-3.6] → 4 tuiles (2×2)."""
        df = pd.DataFrame({
            "decimalLatitude":  [48.4, 49.5],
            "decimalLongitude": [2.4,  3.5],
        })
        mock_gdf = self._make_water_gdf("cours_d_eau.9999")
        with patch("odonata_pipeline.enrich.fetch_water_bodies", return_value=mock_gdf) as mock_fetch:
            with patch("time.sleep"):
                fetch_all_water(df, enrichment_config)
        assert mock_fetch.call_count == 4

    # Cas 6 : déduplication featureId → pas de doublon dans water_gdf
    def test_deduplication_by_feature_id(self, enrichment_config):
        """Same featureId returned by two tiles → appears only once in result."""
        df = pd.DataFrame({
            "decimalLatitude":  [48.0, 49.9],
            "decimalLongitude": [2.0,  3.9],
        })
        same_id_gdf = self._make_water_gdf("cours_d_eau.1001")
        with patch("odonata_pipeline.enrich.fetch_water_bodies", return_value=same_id_gdf):
            with patch("time.sleep"):
                result = fetch_all_water(df, enrichment_config)
        assert result["featureId"].duplicated().sum() == 0
        assert len(result[result["featureId"] == "cours_d_eau.1001"]) == 1

    def test_empty_df_returns_empty_gdf(self, enrichment_config):
        df = pd.DataFrame({"decimalLatitude": [], "decimalLongitude": []})
        result = fetch_all_water(df, enrichment_config)
        assert result.empty

    def test_all_nan_coords_returns_empty_gdf(self, enrichment_config):
        df = pd.DataFrame({
            "decimalLatitude":  [None, None],
            "decimalLongitude": [None, None],
        })
        result = fetch_all_water(df, enrichment_config)
        assert result.empty

    def test_sleep_called_between_tiles(self, enrichment_config):
        """sleep is called N-1 times for N tiles."""
        # lat [48.4, 49.5] lon [2.4, 3.5] → 4 tiles (2×2) → 3 sleeps
        df = pd.DataFrame({
            "decimalLatitude":  [48.4, 49.5],
            "decimalLongitude": [2.4,  3.5],
        })
        config = dict(enrichment_config)
        config["enrichment"] = dict(config["enrichment"])
        config["enrichment"]["wfs_sleep"] = 2.0

        empty = gpd.GeoDataFrame(
            {"featureId": pd.Series([], dtype=str)},
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        )
        with patch("odonata_pipeline.enrich.fetch_water_bodies", return_value=empty):
            with patch("time.sleep") as mock_sleep:
                fetch_all_water(df, config)
        assert mock_sleep.call_count == 3


# ---------------------------------------------------------------------------
# 4. flag_no_water_nearby (cas 1, 2, 3 de CLAUDE.md §9)
# ---------------------------------------------------------------------------

class TestFlagNoWaterNearby:

    # Cas 1 : occurrence proche eau → pas flaggée
    def test_close_occurrence_not_flagged(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        close_row = result[result["gbifID"] == 1]
        assert close_row["HABITAT_NO_WATER_NEARBY"].iloc[0] == False

    # Cas 2 : occurrence loin eau → flaggée
    def test_far_occurrence_flagged(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        far_row = result[result["gbifID"] == 2]
        assert far_row["HABITAT_NO_WATER_NEARBY"].iloc[0] == True

    # Cas 3 : géométrie invalide → ne plante pas
    def test_invalid_geometry_does_not_crash(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        assert isinstance(result, pd.DataFrame)

    def test_adds_flag_column(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        assert "HABITAT_NO_WATER_NEARBY" in result.columns

    def test_adds_reason_column(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        assert "flag_habitat_reason" in result.columns

    def test_flagged_row_has_reason_string(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        far_row = result[result["gbifID"] == 2]
        assert len(far_row["flag_habitat_reason"].iloc[0]) > 0

    def test_reason_mentions_ign(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        far_row = result[result["gbifID"] == 2]
        assert "IGN" in far_row["flag_habitat_reason"].iloc[0]

    def test_not_flagged_row_has_empty_reason(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        close_row = result[result["gbifID"] == 1]
        assert close_row["flag_habitat_reason"].iloc[0] == ""

    def test_nan_coord_row_not_flagged(self, points_df, water_gdf_mock):
        result = flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        nan_row = result[result["gbifID"] == 3]
        assert nan_row["HABITAT_NO_WATER_NEARBY"].iloc[0] == False

    def test_does_not_mutate_input(self, points_df, water_gdf_mock):
        original_cols = list(points_df.columns)
        flag_no_water_nearby(points_df, water_gdf_mock, radius_m=500)
        assert list(points_df.columns) == original_cols

    def test_empty_water_gdf_flags_all_valid_coords(self, points_df):
        empty_water = gpd.GeoDataFrame(
            {"featureId": pd.Series([], dtype=str)},
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        )
        result = flag_no_water_nearby(points_df, empty_water, radius_m=500)
        valid_rows = result[result["decimalLatitude"].notna()]
        assert valid_rows["HABITAT_NO_WATER_NEARBY"].all()

    def test_empty_df_returns_empty_with_columns(self):
        empty_df = pd.DataFrame({
            "decimalLatitude": pd.Series([], dtype=float),
            "decimalLongitude": pd.Series([], dtype=float),
        })
        water = gpd.GeoDataFrame(
            {"featureId": ["cours_d_eau.1"]},
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs="EPSG:4326",
        )
        result = flag_no_water_nearby(empty_df, water, radius_m=500)
        assert "HABITAT_NO_WATER_NEARBY" in result.columns
        assert len(result) == 0


# ---------------------------------------------------------------------------
# 5. run_enrichment (cas 4 de CLAUDE.md §9)
# ---------------------------------------------------------------------------

class TestRunEnrichment:

    # Cas 4 : enrichment disabled → df retourné intact
    def test_disabled_returns_df_intact(self, points_df, enrichment_config):
        config = dict(enrichment_config)
        config["enrichment"] = dict(config["enrichment"])
        config["enrichment"]["enabled"] = False
        result_df, report = run_enrichment(points_df, config)
        assert report == {}
        pd.testing.assert_frame_equal(result_df, points_df)

    def test_disabled_returns_empty_report(self, points_df, enrichment_config):
        config = dict(enrichment_config)
        config["enrichment"] = dict(config["enrichment"])
        config["enrichment"]["enabled"] = False
        _, report = run_enrichment(points_df, config)
        assert report == {}

    def test_returns_tuple(self, points_df, water_gdf_mock, enrichment_config):
        with patch("odonata_pipeline.enrich.fetch_all_water", return_value=water_gdf_mock):
            result = run_enrichment(points_df, enrichment_config)
        assert isinstance(result, tuple) and len(result) == 2

    def test_report_has_required_keys(self, points_df, water_gdf_mock, enrichment_config):
        with patch("odonata_pipeline.enrich.fetch_all_water", return_value=water_gdf_mock):
            _, report = run_enrichment(points_df, enrichment_config)
        required = {
            "tiles_fetched", "water_features_cours_eau", "water_features_surfaces",
            "water_features_total", "flagged_no_water", "flagged_pct", "radius_m",
        }
        assert required.issubset(report.keys())

    def test_report_radius_matches_config(self, points_df, water_gdf_mock, enrichment_config):
        with patch("odonata_pipeline.enrich.fetch_all_water", return_value=water_gdf_mock):
            _, report = run_enrichment(points_df, enrichment_config)
        assert report["radius_m"] == enrichment_config["enrichment"]["habitat_radius_m"]

    def test_report_water_features_total(self, points_df, water_gdf_mock, enrichment_config):
        with patch("odonata_pipeline.enrich.fetch_all_water", return_value=water_gdf_mock):
            _, report = run_enrichment(points_df, enrichment_config)
        assert report["water_features_total"] == len(water_gdf_mock)

    def test_enriched_df_has_flag_column(self, points_df, water_gdf_mock, enrichment_config):
        with patch("odonata_pipeline.enrich.fetch_all_water", return_value=water_gdf_mock):
            enriched_df, _ = run_enrichment(points_df, enrichment_config)
        assert "HABITAT_NO_WATER_NEARBY" in enriched_df.columns

    def test_output_parquet_written(self, points_df, water_gdf_mock, enrichment_config, tmp_path):
        out = tmp_path / "enriched.parquet"
        with patch("odonata_pipeline.enrich.fetch_all_water", return_value=water_gdf_mock):
            run_enrichment(points_df, enrichment_config, output_path=out)
        assert out.exists()
