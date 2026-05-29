"""Point d'entrée CLI : python -m odonata_pipeline

Enchaîne collect → clean → quality → export → mapping et affiche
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
from odonata_pipeline.export import export_dwc_archive
from odonata_pipeline.mapping import render_density_map, render_heatmap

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
    logger.info("Étape 3/5 — Contrôle qualité")
    quality_df, report = run_quality_checks(clean_df, config, quality_path)

    # --- Export DwC-A ---
    logger.info("Étape 4/5 — Export Darwin Core Archive")
    zip_path = export_dwc_archive(quality_df, export_dir)

    # --- Cartographie ---
    logger.info("Étape 5/5 — Cartographie")
    try:
        map_path = render_density_map(quality_df, map_png)
    except FileNotFoundError as exc:
        logger.warning("Carte choroplèthe ignorée : %s", exc)
        map_path = None

    html_path = render_heatmap(quality_df, heatmap_html)

    elapsed = time.perf_counter() - t0

    # --- Résumé ---
    score = report["score_distribution"]
    print("\n" + "=" * 52)
    print("  RÉSUMÉ DU PIPELINE")
    print("=" * 52)
    _print_summary([
        ("Durée totale",            f"{elapsed:.1f} s"),
        ("Occurrences collectées",  f"{n_raw:,}"),
        ("Après nettoyage",         f"{n_clean:,} (−{n_dropped:,})"),
        ("Flaggées qualité",        f"{report['flagged_any']:,} ({report['flagged_any_pct']:.1f}%)"),
        ("  coord. suspectes",      f"{report['coord_suspicious']:,}"),
        ("  date suspectes",        f"{report['date_suspicious']:,}"),
        ("Score moyen / médiane",   f"{score['mean']:.1f} / {score['median']:.0f}"),
        ("Score min",               f"{score['min']}"),
        ("% score > 80",            f"{score['pct_above_80']:.1f}%"),
        ("Archive DwC-A",           str(zip_path.name)),
        ("Carte PNG",               str(map_path.name) if map_path else "—"),
        ("Heatmap HTML",            str(html_path.name)),
    ])
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
