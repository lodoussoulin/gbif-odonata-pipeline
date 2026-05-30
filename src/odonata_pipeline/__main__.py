"""Point d'entrée CLI : python -m odonata_pipeline

Enchaîne collect → clean → quality → enrich → export → mapping et affiche
un résumé tabulaire à la fin.
"""
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Import tardif pour que le logging soit configuré avant les imports du package
from odonata_pipeline.config import load_config
from odonata_pipeline.collect import fetch_occurrences
from odonata_pipeline.clean import run_cleaning_pipeline
from odonata_pipeline.quality import run_quality_checks
from odonata_pipeline.enrich import run_enrichment, fetch_all_water
from odonata_pipeline.export import export_dwc_archive
from odonata_pipeline.mapping import (
    render_density_map,
    render_heatmap,
    render_water_heatmap,
    render_water_flag_choropleth,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _print_summary(rows: list[tuple[str, str]]) -> None:
    col_w = max(len(r[0]) for r in rows) + 2
    val_w = max(len(r[1]) for r in rows) + 2
    sep = "+" + "-" * col_w + "+" + "-" * val_w + "+"
    print(sep)
    for label, value in rows:
        print(f"| {label:<{col_w - 1}}| {value:<{val_w - 1}}|")
    print(sep)


def main() -> int:
    t0 = time.perf_counter()
    logger.info("=== odonata-pipeline démarré ===")

    # --- Config ---
    config = load_config()
    paths = config.get("paths", {})

    raw_path = _PROJECT_ROOT / paths.get("raw_parquet", "data/raw/odonata_raw.parquet")
    clean_path = _PROJECT_ROOT / paths.get("clean_parquet", "data/processed/odonata_clean.parquet")
    quality_path = _PROJECT_ROOT / paths.get("quality_parquet", "data/processed/odonata_quality.parquet")
    map_png = _PROJECT_ROOT / paths.get("map_html", "outputs/maps/density.png").replace(".html", ".png")
    heatmap_html = _PROJECT_ROOT / paths.get("map_html", "outputs/maps/heatmap.html").replace(".png", ".html")
    export_dir = _PROJECT_ROOT / "outputs" / "exports"

    # --- Collecte ---
    logger.info("Étape 1/5 — Collecte GBIF")
    raw_df = fetch_occurrences(config, raw_path)
    n_raw = len(raw_df)

    # --- Nettoyage ---
    logger.info("Étape 2/5 — Nettoyage")
    clean_df = run_cleaning_pipeline(raw_df, config, clean_path)
    n_clean = len(clean_df)
    n_dropped = n_raw - n_clean

    # --- Qualité ---
    logger.info("Étape 3/6 — Contrôle qualité")
    quality_df, report = run_quality_checks(clean_df, config, quality_path)

    # --- Enrichissement OSM (conditionnel) ---
    logger.info("Étape 4/6 — Enrichissement spatial OSM")
    enriched_df, enrich_report = run_enrichment(quality_df, config)

    # --- Export DwC-A ---
    logger.info("Étape 5/6 — Export Darwin Core Archive")
    zip_path = export_dwc_archive(enriched_df, export_dir)

    # --- Cartographie ---
    logger.info("Étape 6/6 — Cartographie")
    maps_dir = _PROJECT_ROOT / "outputs" / "maps"

    try:
        map_path = render_density_map(enriched_df, map_png)
    except FileNotFoundError as exc:
        logger.warning("Carte choroplèthe ignorée : %s", exc)
        map_path = None

    html_path = render_heatmap(enriched_df, heatmap_html)

    water_html_path: Path | None = None
    water_flag_path: Path | None = None
    if enrich_enabled and enrich_report:
        # Fetch water bodies for map overlay (already done inside run_enrichment,
        # but not returned — fetched again here to keep run_enrichment's interface stable)
        try:
            water_gdf = fetch_all_water(enriched_df, config)
            water_html_path = render_water_heatmap(
                enriched_df,
                water_gdf,
                maps_dir / "water_heatmap.html",
            )
        except Exception as exc:
            logger.warning("Heatmap eau ignorée : %s", exc)

        try:
            water_flag_path = render_water_flag_choropleth(
                enriched_df,
                maps_dir / "water_flag.png",
            )
        except FileNotFoundError as exc:
            logger.warning("Carte choroplèthe flag eau ignorée : %s", exc)

    elapsed = time.perf_counter() - t0

    # --- Résumé ---
    score = report["score_distribution"]
    enrich_enabled = bool(config.get("enrichment", {}).get("enabled", False))

    summary_rows: list[tuple[str, str]] = [
        ("Durée totale",            f"{elapsed:.1f} s"),
        ("Occurrences collectées",  f"{n_raw:,}"),
        ("Après nettoyage",         f"{n_clean:,} (−{n_dropped:,})"),
        ("Flaggées qualité",        f"{report['flagged_any']:,} ({report['flagged_any_pct']:.1f}%)"),
        ("  coord. suspectes",      f"{report['coord_suspicious']:,}"),
        ("  date suspectes",        f"{report['date_suspicious']:,}"),
        ("Score moyen / médiane",   f"{score['mean']:.1f} / {score['median']:.0f}"),
        ("Score min",               f"{score['min']}"),
        ("% score > 80",            f"{score['pct_above_80']:.1f}%"),
    ]

    if enrich_enabled and enrich_report:
        summary_rows += [
            ("Sans eau à proximité", (
                f"{enrich_report['flagged_no_water']:,}"
                f" ({enrich_report['flagged_pct']:.1f}%)"
                f" — rayon {enrich_report['radius_m']:.0f}m"
            )),
            ("  tuiles IGN",             str(enrich_report["tiles_fetched"])),
            ("  cours d'eau (lignes)",   f"{enrich_report['water_features_cours_eau']:,}"),
            ("  surfaces hydro (poly)",  f"{enrich_report['water_features_surfaces']:,}"),
            ("  total entités eau",      f"{enrich_report['water_features_total']:,}"),
        ]
    else:
        summary_rows.append(("Enrichissement OSM", "désactivé"))

    summary_rows += [
        ("Archive DwC-A",           str(zip_path.name)),
        ("Carte PNG",               str(map_path.name) if map_path else "—"),
        ("Heatmap HTML",            str(html_path.name)),
        ("Heatmap eau HTML",        str(water_html_path.name) if water_html_path else "—"),
        ("Carte flag eau PNG",      str(water_flag_path.name) if water_flag_path else "—"),
    ]

    print("\n" + "=" * 52)
    print("  RÉSUMÉ DU PIPELINE")
    print("=" * 52)
    _print_summary(summary_rows)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
