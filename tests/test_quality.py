"""Tests pour quality.py — cas pathologiques et invariants métier."""
import re
from datetime import date

import pandas as pd
import pytest

from odonata_pipeline.quality import (
    ALL_FLAGS,
    COORDINATES_COUNTRY_CENTROID,
    COORDINATES_DEPARTMENT_CENTROID,
    COORDINATES_NULL_ISLAND,
    COORDINATE_UNCERTAINTY_HIGH,
    COORDINATE_UNCERTAINTY_MISSING,
    DATE_MONTH_MISSING,
    DATE_YEAR_INVALID,
    HABITAT_NO_WATER_NEARBY,
    _SCORE_PENALTIES,
    compute_quality_score,
    flag_suspicious_coordinates,
    generate_quality_report,
    run_quality_checks,
)

_CURRENT_YEAR = date.today().year


# ---------------------------------------------------------------------------
# Helpers locaux
# ---------------------------------------------------------------------------

def _flagged_df(**overrides) -> pd.DataFrame:
    """DataFrame d'une ligne avec tous les flags à False, modifiable via overrides."""
    row = {f: False for f in ALL_FLAGS}
    row.update(overrides)
    return pd.DataFrame([row])


def _coord_df(lat: float, lon: float, gbif_id: int = 1) -> pd.DataFrame:
    return pd.DataFrame({
        "gbifID": [gbif_id],
        "decimalLatitude": [lat],
        "decimalLongitude": [lon],
    })


# ---------------------------------------------------------------------------
# 1. Constantes de flags
# ---------------------------------------------------------------------------

class TestFlagConstants:

    def test_all_flags_are_strings(self):
        for f in ALL_FLAGS:
            assert isinstance(f, str), f"flag {f!r} n'est pas une str"

    def test_all_flags_are_screaming_snake_case(self):
        pattern = re.compile(r"^[A-Z][A-Z0-9_]+$")
        for f in ALL_FLAGS:
            assert pattern.match(f), f"{f!r} n'est pas en SCREAMING_SNAKE_CASE"

    def test_all_flags_list_contains_every_constant(self):
        expected = {
            COORDINATES_NULL_ISLAND,
            COORDINATES_COUNTRY_CENTROID,
            COORDINATES_DEPARTMENT_CENTROID,
            COORDINATE_UNCERTAINTY_MISSING,
            COORDINATE_UNCERTAINTY_HIGH,
            DATE_YEAR_INVALID,
            DATE_MONTH_MISSING,
            HABITAT_NO_WATER_NEARBY,
        }
        assert set(ALL_FLAGS) == expected

    def test_no_duplicate_in_all_flags(self):
        assert len(ALL_FLAGS) == len(set(ALL_FLAGS))

    def test_score_penalties_cover_all_flags(self):
        assert set(_SCORE_PENALTIES) == set(ALL_FLAGS)

    def test_score_penalties_are_positive_integers(self):
        for flag, penalty in _SCORE_PENALTIES.items():
            assert isinstance(penalty, int) and penalty > 0, flag


# ---------------------------------------------------------------------------
# 2. flag_suspicious_coordinates — détection Null Island et centroids
# ---------------------------------------------------------------------------

class TestFlagSuspiciousCoordinates:

    def test_null_island_flagged(self, minimal_config):
        df = _coord_df(0.0, 0.0)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert bool(result[COORDINATES_NULL_ISLAND].iloc[0])

    def test_normal_coords_not_null_island(self, minimal_config):
        df = _coord_df(47.5, 2.3)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert not result[COORDINATES_NULL_ISLAND].iloc[0]

    def test_nan_coords_not_null_island(self, minimal_config):
        df = pd.DataFrame({"decimalLatitude": [float("nan")], "decimalLongitude": [float("nan")]})
        result = flag_suspicious_coordinates(df, minimal_config)
        assert not result[COORDINATES_NULL_ISLAND].iloc[0]

    def test_country_centroid_exact_match_flagged(self, minimal_config):
        df = _coord_df(46.2276, 2.2137)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert bool(result[COORDINATES_COUNTRY_CENTROID].iloc[0])

    def test_country_centroid_within_tolerance_flagged(self, minimal_config):
        # Centroid France (46.2276, 2.2137) + décalage < 0.05° → doit être flagué
        df = _coord_df(46.25, 2.22)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert bool(result[COORDINATES_COUNTRY_CENTROID].iloc[0])

    def test_coords_outside_tolerance_not_flagged(self, minimal_config):
        # |46.28 - 46.2276| = 0.0524 > 0.05 → pas de flag centroid
        df = _coord_df(46.28, 2.21)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert not result[COORDINATES_COUNTRY_CENTROID].iloc[0]

    def test_department_centroid_flagged(self, minimal_config):
        # Paris (48.8566, 2.3522) est dans minimal_config
        df = _coord_df(48.8566, 2.3522)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert bool(result[COORDINATES_DEPARTMENT_CENTROID].iloc[0])

    def test_normal_coords_not_department_centroid(self, minimal_config):
        df = _coord_df(47.5, 1.5)
        result = flag_suspicious_coordinates(df, minimal_config)
        assert not result[COORDINATES_DEPARTMENT_CENTROID].iloc[0]

    def test_missing_coord_columns_returns_false_flags(self, minimal_config):
        df = pd.DataFrame({"gbifID": [1], "species": ["Anax imperator"]})
        result = flag_suspicious_coordinates(df, minimal_config)
        assert not result[COORDINATES_NULL_ISLAND].iloc[0]
        assert not result[COORDINATES_COUNTRY_CENTROID].iloc[0]
        assert not result[COORDINATES_DEPARTMENT_CENTROID].iloc[0]

    def test_centroid_driven_by_config_not_hardcoded(self):
        """Changer le centroid dans config doit changer ce qui est flagué."""
        custom_config = {
            "quality": {
                "country_centroid": {"lat": 10.0, "lon": 20.0, "tolerance_deg": 0.1},
                "department_centroids": [],
            }
        }
        # Le point custom doit être flagué
        df_custom = _coord_df(10.0, 20.0)
        result_custom = flag_suspicious_coordinates(df_custom, custom_config)
        assert bool(result_custom[COORDINATES_COUNTRY_CENTROID].iloc[0])

        # Le vrai centroid France ne doit PAS être flagué avec ce config
        df_france = _coord_df(46.2276, 2.2137)
        result_france = flag_suspicious_coordinates(df_france, custom_config)
        assert not result_france[COORDINATES_COUNTRY_CENTROID].iloc[0]

    def test_department_centroids_driven_by_config(self):
        """Si department_centroids est vide, aucun centroid dép. ne doit être flagué."""
        config_no_dept = {
            "quality": {
                "country_centroid": {"lat": 46.2276, "lon": 2.2137, "tolerance_deg": 0.05},
                "department_centroids": [],
            }
        }
        df = _coord_df(48.8566, 2.3522)  # Paris — ne doit pas être flagué
        result = flag_suspicious_coordinates(df, config_no_dept)
        assert not result[COORDINATES_DEPARTMENT_CENTROID].iloc[0]


# ---------------------------------------------------------------------------
# 3. Flags sur run_quality_checks (intégration sur sample_raw_df)
# ---------------------------------------------------------------------------

class TestRunQualityChecksFlags:
    """Vérifie que chaque cas pathologique du conftest reçoit le bon flag."""

    def test_null_island_row_gets_flag(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 3]
        assert bool(row[COORDINATES_NULL_ISLAND].iloc[0])

    def test_centroid_france_row_gets_flag(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 4]
        assert bool(row[COORDINATES_COUNTRY_CENTROID].iloc[0])

    def test_nan_uncertainty_row_gets_flag(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 5]
        assert bool(row[COORDINATE_UNCERTAINTY_MISSING].iloc[0])

    def test_future_year_row_gets_flag(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 6]
        assert bool(row[DATE_YEAR_INVALID].iloc[0])

    def test_missing_month_row_gets_flag(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 7]
        assert bool(row[DATE_MONTH_MISSING].iloc[0])

    def test_valid_row_gets_no_flags(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 1].iloc[0]
        for flag in ALL_FLAGS:
            if flag in row.index:  # HABITAT_NO_WATER_NEARBY is set by run_enrichment, not here
                assert not row[flag], f"flag {flag} inattendu sur la ligne de référence"


# ---------------------------------------------------------------------------
# 4. compute_quality_score
# ---------------------------------------------------------------------------

class TestComputeQualityScore:

    def test_no_flags_gives_100(self):
        score = compute_quality_score(_flagged_df())
        assert score.iloc[0] == 100

    def test_null_island_deducts_50(self):
        score = compute_quality_score(_flagged_df(**{COORDINATES_NULL_ISLAND: True}))
        assert score.iloc[0] == 50

    def test_country_centroid_deducts_40(self):
        score = compute_quality_score(_flagged_df(**{COORDINATES_COUNTRY_CENTROID: True}))
        assert score.iloc[0] == 60

    def test_multiple_flags_accumulate_penalties(self):
        # Null Island (-50) + DATE_MONTH_MISSING (-5) = 45
        score = compute_quality_score(_flagged_df(**{
            COORDINATES_NULL_ISLAND: True,
            DATE_MONTH_MISSING: True,
        }))
        assert score.iloc[0] == 45

    def test_score_never_negative(self):
        df = _flagged_df(**{f: True for f in ALL_FLAGS})
        score = compute_quality_score(df)
        assert score.iloc[0] >= 0

    def test_score_never_above_100(self):
        score = compute_quality_score(_flagged_df())
        assert score.iloc[0] <= 100

    def test_missing_flag_columns_gives_100(self):
        df = pd.DataFrame({"gbifID": [1]})
        score = compute_quality_score(df)
        assert score.iloc[0] == 100

    def test_score_series_aligned_to_index(self):
        df = _flagged_df().rename(index={0: 42})
        score = compute_quality_score(df)
        assert 42 in score.index


# ---------------------------------------------------------------------------
# 5. generate_quality_report
# ---------------------------------------------------------------------------

class TestGenerateQualityReport:

    def test_empty_df_returns_zeros(self, empty_df):
        report = generate_quality_report(empty_df)
        assert report["total"] == 0
        assert report["flagged_any"] == 0
        assert report["flagged_any_pct"] == 0.0
        assert report["score_distribution"] == {}

    def test_report_has_all_required_keys(self, sample_raw_df, minimal_config, tmp_path):
        df, report = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        for key in ("total", "flagged_any", "flagged_any_pct",
                    "coord_suspicious", "date_suspicious", "score_distribution"):
            assert key in report

    def test_score_distribution_has_required_keys(self, sample_raw_df, minimal_config, tmp_path):
        _, report = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        for key in ("mean", "min", "max", "median", "pct_above_80"):
            assert key in report["score_distribution"]

    def test_total_matches_dataframe_length(self, sample_raw_df, minimal_config, tmp_path):
        df, report = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert report["total"] == len(df)

    def test_coord_suspicious_counts_only_coord_flags(self, sample_raw_df, minimal_config, tmp_path):
        # sample_raw_df : gbifID=3 (Null Island) et gbifID=4 (centroid France) → 2
        _, report = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert report["coord_suspicious"] == 2

    def test_date_suspicious_counts_only_date_flags(self, sample_raw_df, minimal_config, tmp_path):
        # sample_raw_df : gbifID=6 (future year) et gbifID=7 (month missing) → 2
        _, report = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert report["date_suspicious"] == 2

    def test_flagged_any_pct_between_0_and_100(self, sample_raw_df, minimal_config, tmp_path):
        _, report = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert 0.0 <= report["flagged_any_pct"] <= 100.0


# ---------------------------------------------------------------------------
# 6. run_quality_checks — contrat de retour et persistance
# ---------------------------------------------------------------------------

class TestRunQualityChecks:

    def test_returns_tuple_of_dataframe_and_dict(self, sample_raw_df, minimal_config, tmp_path):
        result = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert isinstance(result, tuple) and len(result) == 2
        df, report = result
        assert isinstance(df, pd.DataFrame)
        assert isinstance(report, dict)

    def test_output_has_quality_score_column(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert "quality_score" in df.columns

    def test_output_has_quality_flags_column(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert "quality_flags" in df.columns

    def test_quality_flags_column_is_pipe_separated_string(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        # La ligne Null Island doit avoir COORDINATES_NULL_ISLAND dans ses flags
        row = df[df["gbifID"] == 3]
        flags = row["quality_flags"].iloc[0]
        assert COORDINATES_NULL_ISLAND in flags.split("|")

    def test_valid_row_has_empty_quality_flags(self, sample_raw_df, minimal_config, tmp_path):
        df, _ = run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        row = df[df["gbifID"] == 1]
        assert row["quality_flags"].iloc[0] == ""

    def test_output_parquet_written(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "q.parquet"
        run_quality_checks(sample_raw_df, minimal_config, out)
        assert out.exists()

    def test_parquet_roundtrip_preserves_score(self, sample_raw_df, minimal_config, tmp_path):
        out = tmp_path / "q.parquet"
        df, _ = run_quality_checks(sample_raw_df, minimal_config, out)
        reloaded = pd.read_parquet(out)
        assert list(reloaded["quality_score"]) == list(df["quality_score"])

    def test_empty_input_returns_empty_df_and_zero_report(self, empty_df, minimal_config, tmp_path):
        df, report = run_quality_checks(empty_df, minimal_config, tmp_path / "q.parquet")
        assert df.empty
        assert report["total"] == 0

    def test_input_not_mutated(self, sample_raw_df, minimal_config, tmp_path):
        cols_before = set(sample_raw_df.columns)
        run_quality_checks(sample_raw_df, minimal_config, tmp_path / "q.parquet")
        assert set(sample_raw_df.columns) == cols_before
