import pandas as pd

df = pd.read_parquet('data/processed/odonata_enriched.parquet')
flagged = df[df['HABITAT_NO_WATER_NEARBY'] == True]
not_flagged = df[df['HABITAT_NO_WATER_NEARBY'] == False]

print(f'Total : {len(df)} occurrences')
print(f'Sans eau a 500m : {len(flagged)} ({len(flagged)/len(df)*100:.1f}%)')
print(f'Avec eau a 500m : {len(not_flagged)} ({len(not_flagged)/len(df)*100:.1f}%)')

print('\nTop 10 especes flaggees sans eau :')
print(flagged['species'].value_counts().head(10))

print('\nScore qualite moyen :')
print('Avec eau :', round(not_flagged['quality_score'].mean(), 1))
print('Sans eau :', round(flagged['quality_score'].mean(), 1))
