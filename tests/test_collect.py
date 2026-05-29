"""Tests for collect.py — tous les appels réseau sont mockés."""
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import call, patch

from odonata_pipeline.collect import fetch_occurrences


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _record(gbif_id: int, species: str = "Anax imperator") -> dict:
    return {
        "gbifID": gbif_id,
        "species": species,
        "decimalLatitude": 48.5,
        "decimalLongitude": 2.3,
        "year": 2022,
        "month": 6,
        "day": 15,
        "basisOfRecord": "HUMAN_OBSERVATION",
        "occurrenceStatus": "PRESENT",
        "coordinateUncertaintyInMeters": 100.0,
    }


def _api_page(records: list[dict], *, end: bool, total: int | None = None) -> dict:
    return {
        "results": records,
        "endOfRecords": end,
        "count": total if total is not None else len(records),
        "limit": 2,
        "offset": 0,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cfg(tmp_path) -> dict:
    """Config minimal avec page_limit=2 pour forcer la pagination en tests."""
    return {
        "gbif": {"taxon_key": 789, "country": "FR", "page_limit": 2},
        "paths": {"raw": str(tmp_path / "odonata_raw.parquet")},
    }


@pytest.fixture
def out(tmp_path) -> Path:
    return tmp_path / "out.parquet"


# ---------------------------------------------------------------------------
# Résultats retournés
# ---------------------------------------------------------------------------

class TestReturnedDataFrame:

    def test_single_page_row_count(self, cfg, out):
        page = _api_page([_record(1), _record(2)], end=True, total=2)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            df = fetch_occurrences(cfg, output_path=out)
        assert len(df) == 2

    def test_two_pages_accumulate(self, cfg, out):
        page1 = _api_page([_record(1), _record(2)], end=False, total=3)
        page2 = _api_page([_record(3)], end=True, total=3)
        with patch("odonata_pipeline.collect.occ.search", side_effect=[page1, page2]):
            df = fetch_occurrences(cfg, output_path=out)
        assert len(df) == 3

    def test_empty_results_returns_empty_dataframe(self, cfg, out):
        page = _api_page([], end=True, total=0)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            df = fetch_occurrences(cfg, output_path=out)
        assert isinstance(df, pd.DataFrame)
        assert df.empty


# ---------------------------------------------------------------------------
# Persistance Parquet
# ---------------------------------------------------------------------------

class TestParquetOutput:

    def test_file_is_created(self, cfg, out):
        page = _api_page([_record(1)], end=True)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            fetch_occurrences(cfg, output_path=out)
        assert out.exists()

    def test_roundtrip_preserves_row_count(self, cfg, out):
        page = _api_page([_record(1), _record(2)], end=True)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            fetch_occurrences(cfg, output_path=out)
        assert len(pd.read_parquet(out)) == 2

    def test_roundtrip_preserves_gbif_id(self, cfg, out):
        page = _api_page([_record(42)], end=True)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            fetch_occurrences(cfg, output_path=out)
        assert pd.read_parquet(out)["gbifID"].iloc[0] == 42

    def test_empty_results_still_writes_file(self, cfg, out):
        page = _api_page([], end=True, total=0)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            fetch_occurrences(cfg, output_path=out)
        assert out.exists()

    def test_output_path_parent_created_if_missing(self, cfg, tmp_path):
        nested_out = tmp_path / "deep" / "nested" / "out.parquet"
        page = _api_page([_record(1)], end=True)
        with patch("odonata_pipeline.collect.occ.search", return_value=page):
            fetch_occurrences(cfg, output_path=nested_out)
        assert nested_out.exists()


# ---------------------------------------------------------------------------
# Paramètres transmis à l'API GBIF
# ---------------------------------------------------------------------------

class TestApiCallParameters:

    def test_correct_params_on_first_call(self, cfg, out):
        page = _api_page([], end=True)
        with patch("odonata_pipeline.collect.occ.search", return_value=page) as mock:
            fetch_occurrences(cfg, output_path=out)
        mock.assert_called_once_with(
            taxonKey=789,
            country="FR",
            hasGeospatialIssue=False,
            limit=2,
            offset=0,
        )

    def test_geospatial_issue_always_false(self, cfg, out):
        """Filtre hasGeospatialIssue=False appliqué dès la collecte (cf. CLAUDE.md §2)."""
        page = _api_page([], end=True)
        with patch("odonata_pipeline.collect.occ.search", return_value=page) as mock:
            fetch_occurrences(cfg, output_path=out)
        _, kwargs = mock.call_args
        assert kwargs["hasGeospatialIssue"] is False

    def test_offset_increments_across_pages(self, cfg, out):
        page1 = _api_page([_record(1), _record(2)], end=False, total=4)
        page2 = _api_page([_record(3), _record(4)], end=True, total=4)
        with patch("odonata_pipeline.collect.occ.search", side_effect=[page1, page2]) as mock:
            fetch_occurrences(cfg, output_path=out)
        assert mock.call_args_list == [
            call(taxonKey=789, country="FR", hasGeospatialIssue=False, limit=2, offset=0),
            call(taxonKey=789, country="FR", hasGeospatialIssue=False, limit=2, offset=2),
        ]


# ---------------------------------------------------------------------------
# Erreurs de configuration
# ---------------------------------------------------------------------------

class TestConfigValidation:

    def test_missing_gbif_section_raises_value_error(self, out):
        bad = {"paths": {"raw": str(out)}}
        with pytest.raises(ValueError, match="gbif"):
            fetch_occurrences(bad, output_path=out)

    def test_missing_taxon_key_raises_value_error(self, out):
        bad = {"gbif": {"country": "FR", "page_limit": 2}, "paths": {"raw": str(out)}}
        with pytest.raises(ValueError, match="taxon_key"):
            fetch_occurrences(bad, output_path=out)

    def test_missing_country_raises_value_error(self, out):
        bad = {"gbif": {"taxon_key": 789, "page_limit": 2}, "paths": {"raw": str(out)}}
        with pytest.raises(ValueError, match="country"):
            fetch_occurrences(bad, output_path=out)
