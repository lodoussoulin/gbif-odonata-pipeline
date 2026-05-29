import io
import logging
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Darwin Core term URI mapping  (colonne pandas → URI DwC complète)
# Seules les colonnes présentes dans ce dict sont exportées dans l'archive.
# ---------------------------------------------------------------------------

DWC_TERMS: dict[str, str] = {
    # -- Identifiants GBIF --
    "gbifID":               "http://rs.gbif.org/terms/1.0/gbifID",
    "datasetKey":           "http://rs.gbif.org/terms/1.0/datasetKey",
    "occurrenceID":         "http://rs.tdwg.org/dwc/terms/occurrenceID",
    # -- Occurrence --
    "basisOfRecord":        "http://rs.tdwg.org/dwc/terms/basisOfRecord",
    "occurrenceStatus":     "http://rs.tdwg.org/dwc/terms/occurrenceStatus",
    # -- Taxon --
    "scientificName":       "http://rs.tdwg.org/dwc/terms/scientificName",
    "species":              "http://rs.tdwg.org/dwc/terms/species",
    "genus":                "http://rs.tdwg.org/dwc/terms/genus",
    "family":               "http://rs.tdwg.org/dwc/terms/family",
    "order":                "http://rs.tdwg.org/dwc/terms/order",
    "class":                "http://rs.tdwg.org/dwc/terms/class",
    "phylum":               "http://rs.tdwg.org/dwc/terms/phylum",
    "kingdom":              "http://rs.tdwg.org/dwc/terms/kingdom",
    "taxonRank":            "http://rs.tdwg.org/dwc/terms/taxonRank",
    # -- Localisation --
    "decimalLatitude":      "http://rs.tdwg.org/dwc/terms/decimalLatitude",
    "decimalLongitude":     "http://rs.tdwg.org/dwc/terms/decimalLongitude",
    "coordinateUncertaintyInMeters":
                            "http://rs.tdwg.org/dwc/terms/coordinateUncertaintyInMeters",
    "countryCode":          "http://rs.tdwg.org/dwc/terms/countryCode",
    "stateProvince":        "http://rs.tdwg.org/dwc/terms/stateProvince",
    "locality":             "http://rs.tdwg.org/dwc/terms/locality",
    # -- Événement --
    "eventDate":            "http://rs.tdwg.org/dwc/terms/eventDate",
    "year":                 "http://rs.tdwg.org/dwc/terms/year",
    "month":                "http://rs.tdwg.org/dwc/terms/month",
    "day":                  "http://rs.tdwg.org/dwc/terms/day",
    # -- Flags GBIF --
    "hasGeospatialIssue":   "http://rs.gbif.org/terms/1.0/hasGeospatialIssue",
    "issue":                "http://rs.gbif.org/terms/1.0/issue",
}


def export_dwc_archive(
    df: pd.DataFrame,
    output_dir: Path,
    archive_name: str = "odonata_france_dwc",
) -> Path:
    """Export a DataFrame as a Darwin Core Archive (.zip).

    The archive contains exactly two files:

    - ``occurrence.csv``: occurrences filtered to the columns present in
      :data:`DWC_TERMS`, in UTF-8, comma-separated.
    - ``meta.xml``: DwC-A descriptor mapping each column index to its full
      DwC term URI.

    No temporary files are written to disk during the process.

    Args:
        df: DataFrame to export (typically the quality-flagged output).
            Columns not present in :data:`DWC_TERMS` are silently ignored.
        output_dir: Directory where the ``.zip`` will be created.
            Created automatically if it does not exist.
        archive_name: Base name of the archive file, **without** the ``.zip``
            extension (default: ``"odonata_france_dwc"``).

    Returns:
        :class:`pathlib.Path` pointing to the created ``.zip`` file.

    Raises:
        ValueError: If *archive_name* is empty.
    """
    if not archive_name:
        raise ValueError("archive_name must not be empty")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{archive_name}.zip"

    # Colonnes DwC disponibles dans ce DataFrame, dans l'ordre du DataFrame.
    # gbifID en tête si présent pour être l'élément <id index="0"/>.
    dwc_cols = [col for col in df.columns if col in DWC_TERMS]
    if "gbifID" in dwc_cols:
        dwc_cols = ["gbifID"] + [c for c in dwc_cols if c != "gbifID"]

    if not dwc_cols:
        logger.warning("Aucune colonne DwC reconnue dans le DataFrame — archive vide")

    export_df = df[dwc_cols] if dwc_cols else pd.DataFrame()

    # Construction du CSV en mémoire (pas de fichier temporaire)
    csv_buffer = io.StringIO()
    export_df.to_csv(csv_buffer, index=False, encoding="utf-8")
    csv_bytes = csv_buffer.getvalue().encode("utf-8")

    meta_bytes = _build_meta_xml(dwc_cols).encode("utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("occurrence.csv", csv_bytes)
        zf.writestr("meta.xml", meta_bytes)

    logger.info(
        "DwC-A archive créée : %s (%d occurrences, %d colonnes DwC)",
        zip_path,
        len(df),
        len(dwc_cols),
    )
    return zip_path


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _build_meta_xml(columns: list[str]) -> str:
    """Build a DwC-A meta.xml descriptor for the given column list.

    The first column is used as ``<id>`` (record identifier). All other
    columns present in :data:`DWC_TERMS` are mapped with ``<field>``.
    """
    id_index = 0  # gbifID est toujours placé en tête par export_dwc_archive

    field_elements = []
    for i, col in enumerate(columns):
        if i == id_index:
            continue  # colonne identifiant → élément <id>, pas <field>
        if col in DWC_TERMS:
            field_elements.append(
                f'    <field index="{i}" term="{DWC_TERMS[col]}"/>'
            )

    fields_block = "\n".join(field_elements)

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<archive xmlns="http://rs.tdwg.org/dwc/text/"\n'
        '         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
        '         xsi:schemaLocation="http://rs.tdwg.org/dwc/text/'
        ' http://rs.tdwg.org/dwc/text/tdwg_dwc_text.xsd">\n'
        '  <core encoding="UTF-8"\n'
        '        fieldsTerminatedBy=","\n'
        '        linesTerminatedBy="\\n"\n'
        '        fieldsEnclosedBy="&quot;"\n'
        '        ignoreHeaderLines="1"\n'
        '        rowType="http://rs.tdwg.org/dwc/terms/Occurrence">\n'
        '    <files>\n'
        '      <location>occurrence.csv</location>\n'
        '    </files>\n'
        f'    <id index="{id_index}"/>\n'
        f'{fields_block}\n'
        '  </core>\n'
        '</archive>'
    )
