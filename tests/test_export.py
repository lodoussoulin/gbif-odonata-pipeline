"""Tests pour export.py — Darwin Core Archive."""
import csv
import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from odonata_pipeline.export import DWC_TERMS, export_dwc_archive

# Namespace DwC-A utilisé dans meta.xml
_DWC_TEXT_NS = "http://rs.tdwg.org/dwc/text/"

# Inversion du mapping pour les assertions (URI → nom de colonne)
_TERM_TO_COL: dict[str, str] = {v: k for k, v in DWC_TERMS.items()}


# ---------------------------------------------------------------------------
# Helpers locaux
# ---------------------------------------------------------------------------

def _open_zip(zip_path: Path) -> zipfile.ZipFile:
    return zipfile.ZipFile(zip_path, "r")


def _read_csv_from_zip(zip_path: Path) -> tuple[list[str], list[list[str]]]:
    """Retourne (headers, rows) lus depuis occurrence.csv dans l'archive."""
    with _open_zip(zip_path) as zf:
        with zf.open("occurrence.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            rows = list(reader)
    return rows[0], rows[1:]


def _parse_meta_xml(zip_path: Path) -> ET.Element:
    """Parse meta.xml et retourne l'élément racine <archive>."""
    with _open_zip(zip_path) as zf:
        with zf.open("meta.xml") as f:
            return ET.parse(f).getroot()


# ---------------------------------------------------------------------------
# 1. Création de l'archive
# ---------------------------------------------------------------------------

class TestArchiveCreation:

    def test_returns_path_object(self, sample_raw_df, tmp_path):
        result = export_dwc_archive(sample_raw_df, tmp_path)
        assert isinstance(result, Path)

    def test_zip_file_exists(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        assert path.exists()

    def test_archive_name_used_as_filename(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path, archive_name="mon_export")
        assert path.name == "mon_export.zip"

    def test_default_archive_name(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        assert path.name == "odonata_france_dwc.zip"

    def test_output_dir_created_if_missing(self, sample_raw_df, tmp_path):
        new_dir = tmp_path / "exports" / "dwc"
        export_dwc_archive(sample_raw_df, new_dir)
        assert new_dir.is_dir()

    def test_empty_archive_name_raises(self, sample_raw_df, tmp_path):
        with pytest.raises(ValueError, match="archive_name"):
            export_dwc_archive(sample_raw_df, tmp_path, archive_name="")

    def test_returned_path_points_to_zip(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        assert zipfile.is_zipfile(path)


# ---------------------------------------------------------------------------
# 2. Contenu — occurrence.csv
# ---------------------------------------------------------------------------

class TestOccurrenceCsv:

    def test_occurrence_csv_present_in_zip(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        with _open_zip(path) as zf:
            assert "occurrence.csv" in zf.namelist()

    def test_row_count_matches_dataframe(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        _, rows = _read_csv_from_zip(path)
        assert len(rows) == len(sample_raw_df)

    def test_csv_contains_dwc_columns_only(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        headers, _ = _read_csv_from_zip(path)
        for col in headers:
            assert col in DWC_TERMS, f"Colonne non-DwC exportée : {col!r}"

    def test_gbif_id_is_first_column(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        headers, _ = _read_csv_from_zip(path)
        assert headers[0] == "gbifID"

    def test_core_dwc_columns_exported(self, sample_raw_df, tmp_path):
        """Les colonnes DwC présentes dans sample_raw_df apparaissent dans le CSV."""
        path = export_dwc_archive(sample_raw_df, tmp_path)
        headers, _ = _read_csv_from_zip(path)
        for col in ("species", "decimalLatitude", "decimalLongitude", "year"):
            assert col in headers

    def test_gbif_id_values_preserved(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        headers, rows = _read_csv_from_zip(path)
        id_col = headers.index("gbifID")
        exported_ids = {r[id_col] for r in rows}
        original_ids = {str(v) for v in sample_raw_df["gbifID"]}
        assert exported_ids == original_ids

    def test_empty_df_produces_header_only_csv(self, empty_df, tmp_path):
        path = export_dwc_archive(empty_df, tmp_path)
        headers, rows = _read_csv_from_zip(path)
        assert isinstance(headers, list)
        assert rows == []

    def test_non_dwc_columns_not_exported(self, tmp_path):
        """Colonnes hors DwC (quality_score, flags…) absentes du CSV."""
        df = pd.DataFrame({
            "gbifID": [1],
            "species": ["Anax imperator"],
            "quality_score": [95],
            "COORDINATES_NULL_ISLAND": [False],
        })
        path = export_dwc_archive(df, tmp_path)
        headers, _ = _read_csv_from_zip(path)
        assert "quality_score" not in headers
        assert "COORDINATES_NULL_ISLAND" not in headers


# ---------------------------------------------------------------------------
# 3. Contenu — meta.xml
# ---------------------------------------------------------------------------

class TestMetaXml:

    def test_meta_xml_present_in_zip(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        with _open_zip(path) as zf:
            assert "meta.xml" in zf.namelist()

    def test_meta_xml_is_valid_xml(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)   # lève ET.ParseError si invalide
        assert root is not None

    def test_meta_xml_root_has_dwc_namespace(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        assert root.tag == f"{{{_DWC_TEXT_NS}}}archive"

    def test_core_row_type_is_occurrence(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        core = root.find(f"{{{_DWC_TEXT_NS}}}core")
        assert core is not None
        assert core.attrib["rowType"] == "http://rs.tdwg.org/dwc/terms/Occurrence"

    def test_location_points_to_occurrence_csv(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        loc = root.find(f".//{{{_DWC_TEXT_NS}}}location")
        assert loc is not None and loc.text == "occurrence.csv"

    def test_all_field_terms_are_full_uris(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        fields = root.findall(f".//{{{_DWC_TEXT_NS}}}field")
        assert len(fields) > 0, "meta.xml ne contient aucun élément <field>"
        for field in fields:
            term = field.attrib["term"]
            assert term.startswith("http://"), f"URI non complète : {term!r}"

    def test_gbif_id_is_id_element_not_field(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        id_elem = root.find(f".//{{{_DWC_TEXT_NS}}}id")
        assert id_elem is not None
        # gbifID doit être l'<id>, pas un <field>
        field_terms = [
            f.attrib["term"]
            for f in root.findall(f".//{{{_DWC_TEXT_NS}}}field")
        ]
        assert DWC_TERMS["gbifID"] not in field_terms

    def test_field_index_matches_csv_column_position(self, sample_raw_df, tmp_path):
        """L'index dans chaque <field> doit correspondre à la position dans le CSV."""
        path = export_dwc_archive(sample_raw_df, tmp_path)
        headers, _ = _read_csv_from_zip(path)
        root = _parse_meta_xml(path)

        for field in root.findall(f".//{{{_DWC_TEXT_NS}}}field"):
            idx = int(field.attrib["index"])
            term = field.attrib["term"]
            expected_col = _TERM_TO_COL[term]
            assert headers[idx] == expected_col, (
                f"index={idx} pointe vers '{headers[idx]}' "
                f"mais le terme {term!r} attend '{expected_col}'"
            )

    def test_decimal_latitude_has_correct_uri(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        terms = {f.attrib["term"] for f in root.findall(f".//{{{_DWC_TEXT_NS}}}field")}
        assert "http://rs.tdwg.org/dwc/terms/decimalLatitude" in terms

    def test_decimal_longitude_has_correct_uri(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        terms = {f.attrib["term"] for f in root.findall(f".//{{{_DWC_TEXT_NS}}}field")}
        assert "http://rs.tdwg.org/dwc/terms/decimalLongitude" in terms

    def test_species_has_correct_uri(self, sample_raw_df, tmp_path):
        path = export_dwc_archive(sample_raw_df, tmp_path)
        root = _parse_meta_xml(path)
        terms = {f.attrib["term"] for f in root.findall(f".//{{{_DWC_TEXT_NS}}}field")}
        assert "http://rs.tdwg.org/dwc/terms/species" in terms


# ---------------------------------------------------------------------------
# 4. Absence de fichiers temporaires
# ---------------------------------------------------------------------------

class TestNoTempFiles:

    def test_only_zip_in_output_dir(self, sample_raw_df, tmp_path):
        export_dir = tmp_path / "out"
        export_dwc_archive(sample_raw_df, export_dir)
        created = list(export_dir.iterdir())
        assert len(created) == 1
        assert created[0].suffix == ".zip"

    def test_no_csv_file_outside_zip(self, sample_raw_df, tmp_path):
        export_dwc_archive(sample_raw_df, tmp_path)
        csv_files = list(tmp_path.glob("*.csv"))
        assert csv_files == []

    def test_no_xml_file_outside_zip(self, sample_raw_df, tmp_path):
        export_dwc_archive(sample_raw_df, tmp_path)
        xml_files = list(tmp_path.glob("*.xml"))
        assert xml_files == []
