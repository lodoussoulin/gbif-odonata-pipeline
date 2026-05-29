"""Fixtures pytest partagées entre tous les modules de test."""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

_CURRENT_YEAR = date.today().year

# Coordonnées de référence (cf. CLAUDE.md §2)
_NULL_ISLAND = (0.0, 0.0)
_CENTROID_FRANCE = (46.2276, 2.2137)


def _row(
    gbif_id: int,
    lat: float = 47.5,
    lon: float = 1.5,
    species: str = "Anax imperator",
    year: float = 2022.0,
    month: float = 6.0,
    day: float = 15.0,
    uncertainty: float = 250.0,
    status: str = "PRESENT",
) -> dict:
    return {
        "gbifID": gbif_id,
        "species": species,
        "scientificName": f"{species} Leach, 1815",
        "decimalLatitude": lat,
        "decimalLongitude": lon,
        "coordinateUncertaintyInMeters": uncertainty,
        "year": year,
        "month": month,
        "day": day,
        "basisOfRecord": "HUMAN_OBSERVATION",
        "occurrenceStatus": status,
        "hasGeospatialIssue": False,
        "issue": "",
    }


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """DataFrame brut couvrant tous les cas pathologiques du CLAUDE.md §5.

    Contenu des lignes (8 au total) :
    - gbifID=1  : occurrence valide de référence
    - gbifID=1  : DOUBLON exact sur gbifID (doit être supprimé par clean.py)
    - gbifID=3  : Null Island (0.0, 0.0) — doit être conservé par clean.py
    - gbifID=4  : Centroid France (46.2276, 2.2137) — doit être conservé
    - gbifID=5  : coordinateUncertaintyInMeters = NaN — NE DOIT PAS être supprimé
    - gbifID=6  : year > année courante — doit être conservé
    - gbifID=7  : month = NaN, year renseigné (DATE_MONTH_MISSING à flaguer plus tard)
    - gbifID=8  : occurrenceStatus = ABSENT — doit être supprimé par clean.py
    """
    rows = [
        _row(1),                                                    # référence
        _row(1),                                                    # doublon gbifID
        _row(3, lat=_NULL_ISLAND[0], lon=_NULL_ISLAND[1]),         # Null Island
        _row(4, lat=_CENTROID_FRANCE[0], lon=_CENTROID_FRANCE[1]), # centroid France
        _row(5, uncertainty=math.nan),                              # uncertainty NaN
        _row(6, year=float(_CURRENT_YEAR + 2)),                    # année future
        _row(7, month=math.nan),                                    # mois absent
        _row(8, status="ABSENT"),                                   # absent
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def empty_df() -> pd.DataFrame:
    """DataFrame vide avec le schéma minimal GBIF."""
    return pd.DataFrame(
        columns=[
            "gbifID", "species", "decimalLatitude", "decimalLongitude",
            "coordinateUncertaintyInMeters", "year", "month", "day",
            "occurrenceStatus",
        ]
    )


@pytest.fixture
def minimal_config(tmp_path) -> dict:
    return {
        "gbif": {"taxon_key": 789, "country": "FR", "page_limit": 2},
        "quality": {
            "max_coordinate_uncertainty_m": 10000,
            "country_centroid": {"lat": 46.2276, "lon": 2.2137, "tolerance_deg": 0.05},
            "department_centroids": [
                {"name": "Paris", "lat": 48.8566, "lon": 2.3522},
            ],
        },
        "paths": {
            "raw": str(tmp_path / "odonata_raw.parquet"),
            "processed": str(tmp_path / "odonata_clean.parquet"),
            "quality": str(tmp_path / "odonata_quality.parquet"),
        },
    }
