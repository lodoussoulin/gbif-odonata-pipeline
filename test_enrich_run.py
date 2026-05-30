from pathlib import Path
from odonata_pipeline.config import load_config
from odonata_pipeline.enrich import run_enrichment
import pandas as pd

config = load_config()
df = pd.read_parquet('data/processed/odonata_quality.parquet')
print(f'Test sur {len(df)} occurrences...')

enriched_df, report = run_enrichment(df, config, Path('data/processed/odonata_enriched.parquet'))
print(f'Rapport : {report}')

if 'flag_habitat_no_water' in enriched_df.columns:
    n = enriched_df['flag_habitat_no_water'].sum()
    print(f'Sans eau a 500m : {n} ({n/len(enriched_df)*100:.1f}%)')
