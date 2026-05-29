"""Tests pour clean.py — comportements sur données pathologiques (CLAUDE.md §5)."""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from odonata_pipeline.clean import run_cleaning_pipeline

_CURRENT_YEAR = date.today().year


# ---------------------------------------------------------------------------
# DataFrame vide
# ---------------------------------------------------------------------------

class TestEmptyDataFrame:

    def test_returns_empty_dataframe(self, empty_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(empty_df, minimal_config, output_path=out)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_empty_input_writes_file(self, empty_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        run_cleaning_pipeline(empty_df, minimal_config, output_path=out)
        assert out.exists()


# ---------------------------------------------------------------------------
# Tolérance aux colonnes absentes
# ---------------------------------------------------------------------------

class TestMissingColumns:

    def test_no_gbif_id_column_no_crash(self, minimal_config, tmp_path):
        df = pd.DataFrame({"species": ["Anax imperator", "Anax imperator"]})
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        # sans gbifID, pas de dédup → toutes les lignes conservées
        assert len(result) == 2

    def test_no_occurrence_status_column_no_crash(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [1, 2],
            "decimalLatitude": [47.0, 48.0],
            "decimalLongitude": [2.0, 3.0],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert len(result) == 2

    def test_no_coordinate_columns_no_crash(self, minimal_config, tmp_path):
        df = pd.DataFrame({"gbifID": [1], "occurrenceStatus": ["PRESENT"]})
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert len(result) == 1

    def test_no_date_columns_no_crash(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [1],
            "decimalLatitude": [47.0],
            "decimalLongitude": [2.0],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Déduplication sur gbifID
# ---------------------------------------------------------------------------

class TestGbifIdDeduplication:

    def test_duplicate_row_is_removed(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        # sample_raw_df contient 1 doublon gbifID=1 et 1 ABSENT → 8 - 2 = 6
        assert len(result) == 6

    def test_duplicated_gbif_id_appears_once(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        assert result["gbifID"].value_counts().max() == 1

    def test_non_duplicate_rows_all_retained(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [10, 20, 30],
            "occurrenceStatus": ["PRESENT", "PRESENT", "PRESENT"],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert len(result) == 3


# ---------------------------------------------------------------------------
# Suppression des occurrences ABSENT
# ---------------------------------------------------------------------------

class TestAbsentOccurrenceRemoval:

    def test_absent_row_not_in_output(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        assert "ABSENT" not in result["occurrenceStatus"].str.upper().values

    def test_present_rows_all_kept(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [1, 2, 3],
            "occurrenceStatus": ["PRESENT", "ABSENT", "PRESENT"],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert set(result["gbifID"]) == {1, 3}

    def test_absent_case_insensitive(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [1, 2],
            "occurrenceStatus": ["absent", "PRESENT"],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert len(result) == 1
        assert result["gbifID"].iloc[0] == 2


# ---------------------------------------------------------------------------
# Lignes pathologiques conservées (le flagage est délégué à quality.py)
# ---------------------------------------------------------------------------

class TestPathologicalRowsPreserved:

    def test_null_island_row_not_removed(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        null_island = result[
            (result["decimalLatitude"] == 0.0) & (result["decimalLongitude"] == 0.0)
        ]
        assert len(null_island) == 1

    def test_centroid_france_row_not_removed(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        centroid = result[result["gbifID"] == 4]
        assert len(centroid) == 1

    def test_nan_uncertainty_row_not_removed(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        nan_unc = result[result["coordinateUncertaintyInMeters"].isna()]
        assert len(nan_unc) == 1

    def test_future_year_row_not_removed(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        future = result[result["year"] > _CURRENT_YEAR]
        assert len(future) == 1

    def test_missing_month_row_not_removed(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        no_month = result[result["month"].isna() & result["year"].notna()]
        assert len(no_month) == 1


# ---------------------------------------------------------------------------
# Conversion des types
# ---------------------------------------------------------------------------

class TestTypeCasting:

    def test_coordinates_are_float64(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        assert result["decimalLatitude"].dtype == np.float64
        assert result["decimalLongitude"].dtype == np.float64

    def test_string_coordinates_cast_to_float(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [1],
            "decimalLatitude": ["47.5"],
            "decimalLongitude": ["2.3"],
            "occurrenceStatus": ["PRESENT"],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert result["decimalLatitude"].dtype == np.float64
        assert result["decimalLatitude"].iloc[0] == pytest.approx(47.5)

    def test_invalid_coordinate_coerced_to_nan(self, minimal_config, tmp_path):
        df = pd.DataFrame({
            "gbifID": [1],
            "decimalLatitude": ["not_a_number"],
            "decimalLongitude": [2.3],
            "occurrenceStatus": ["PRESENT"],
        })
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(df, minimal_config, output_path=out)
        assert math.isnan(result["decimalLatitude"].iloc[0])

    def test_year_is_numeric(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        assert pd.api.types.is_numeric_dtype(result["year"])

    def test_month_nan_preserved_after_cast(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        # La ligne gbifID=7 a month=NaN : elle doit rester NaN, pas 0 ni une erreur
        assert result.loc[result["gbifID"] == 7, "month"].isna().all()


# ---------------------------------------------------------------------------
# Persistance Parquet
# ---------------------------------------------------------------------------

class TestParquetOutput:

    def test_file_created_at_output_path(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        assert out.exists()

    def test_roundtrip_preserves_row_count(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "clean.parquet"
        result = run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        reloaded = pd.read_parquet(out)
        assert len(reloaded) == len(result)

    def test_input_dataframe_not_mutated(self, sample_raw_df, minimal_config, tmp_path):
        original_len = len(sample_raw_df)
        out = tmp_path / "clean.parquet"
        run_cleaning_pipeline(sample_raw_df, minimal_config, output_path=out)
        assert len(sample_raw_df) == original_len
