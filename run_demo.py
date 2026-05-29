"""
Script de démonstration — lance le pipeline sur ~3 000 occurrences GBIF.

Usage (depuis la racine du projet) :
    uv run python run_demo.py
"""
import logging
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

from odonata_pipeline.config import load_config
from odonata_pipeline.collect import fetch_occurrences
from odonata_pipeline.clean import run_cleaning_pipeline
from odonata_pipeline.quality import ALL_FLAGS, run_quality_checks

# --- Configuration --------------------------------------------------------
config = load_config()
config["gbif"]["max_occurrences"] = 3000   # limite pour le test rapide

# --- Collecte -------------------------------------------------------------
raw_path = Path("data/raw/odonata_raw.parquet")
raw_df = fetch_occurrences(config, output_path=raw_path)
print(f"\nCollecté  : {len(raw_df):>6} occurrences  →  {raw_path}")

# --- Nettoyage ------------------------------------------------------------
clean_path = Path("data/processed/odonata_clean.parquet")
clean_df = run_cleaning_pipeline(raw_df, config, output_path=clean_path)
dropped = len(raw_df) - len(clean_df)
print(f"Nettoyé   : {len(clean_df):>6} occurrences  ({dropped} supprimées)  →  {clean_path}")

# --- Qualité --------------------------------------------------------------
quality_path = Path("data/processed/odonata_quality.parquet")
quality_df, report = run_quality_checks(clean_df, config, output_path=quality_path)

print(f"Qualité   : {len(quality_df):>6} occurrences  →  {quality_path}")
print()
print("── Rapport qualité ──────────────────────────────────────")
print(f"  Total                : {report['total']}")
print(f"  Flaggées (au moins 1): {report['flagged_any']}  ({report['flagged_any_pct']} %)")
print(f"  Coordonnées suspectes: {report['coord_suspicious']}")
print(f"  Dates suspectes      : {report['date_suspicious']}")
dist = report["score_distribution"]
if dist:
    print(f"  Score moyen          : {dist['mean']}/100")
    print(f"  Score min / max      : {dist['min']} / {dist['max']}")
    print(f"  Score ≥ 80           : {dist['pct_above_80']} %")
print("─────────────────────────────────────────────────────────")


# --- Exploration des flags ------------------------------------------------
flag_cols = [f for f in ALL_FLAGS if f in quality_df.columns]
print("\nDistribution des flags :")
for col in flag_cols:
    n = int(quality_df[col].sum())
    print(f"  {col}: {n} ({n / len(quality_df) * 100:.1f} %)")

if "basisOfRecord" in quality_df.columns:
    print("\nbasisOfRecord :\n", quality_df["basisOfRecord"].value_counts().to_string())
