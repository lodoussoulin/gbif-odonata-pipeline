# odonata-pipeline

Pipeline Python de collecte, nettoyage, contrôle qualité et export des occurrences
d'**Odonates de France** (libellules & demoiselles) issues de l'API GBIF.

![pytest](https://img.shields.io/badge/tests-188%20passed-brightgreen)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![licence](https://img.shields.io/badge/licence-MIT-lightgrey)

---

## Flux de données

```
API GBIF
  └─→ collect.py        fetch_occurrences()
        └─→ raw.parquet
              └─→ clean.py         run_cleaning_pipeline()
                    └─→ clean.parquet
                          └─→ quality.py      run_quality_checks()
                                └─→ quality.parquet
                                      └─→ enrich.py    run_enrichment()
                                            └─→ enriched.parquet
                                                  ├─→ export.py    export_dwc_archive()  →  .zip (DwC-A)
                                                  └─→ mapping.py   render_density_map()  →  .png
                                                                    render_heatmap()      →  .html
```

---

## Résultats sur données réelles

Exécution sur 15 000 occurrences GBIF · Odonata · France métropolitaine · mai 2026.

| Métrique | Valeur |
|---|---|
| Occurrences collectées | 15 000 |
| Doublons gbifID supprimés | 0 |
| Occurrences ABSENT supprimées | 0 |
| Occurrences flaggées (qualité) | 3 936 (26,2 %) |
| dont centroids départementaux | 143 |
| dont Null Island | 0 |
| Score qualité moyen | 96 / 100 |
| Score qualité médiane | 100 / 100 |
| Score qualité minimum | 55 / 100 |
| Occurrences avec score > 80 | 99,0 % |
| Colonnes Darwin Core exportées | 24 |
| Départements couverts (carte) | 96 / 96 |
| Tronçons BD TOPO IGN récupérés | 25 455 |
| Occurrences sans eau à 500m | 8 819 (58,8 %) |

### Carte de densité par département

![Densité des occurrences d'Odonates par département](doc/density.png)

---

## Installation

```bash
git clone https://github.com/<your-username>/odonata-pipeline.git
cd odonata-pipeline
pip install -e ".[dev]"
```

Copiez `.env.example` en `.env` et renseignez vos identifiants GBIF :

```bash
cp .env.example .env
# éditez .env : GBIF_USERNAME, GBIF_PASSWORD, GBIF_EMAIL
```

Lancez le pipeline complet :

```bash
python -m odonata_pipeline
```

---

## Flags qualité (logique SINP)

Les flags suivent la nomenclature du SINP (Système d'Information sur la Nature et les
Paysages). Chaque occurrence reçoit un score de 0 à 100, calculé par déduction de
pénalités.

| Flag | Pénalité | Description |
|---|---|---|
| `COORDINATES_NULL_ISLAND` | −50 | Coordonnées (0°N, 0°E) — valeur par défaut |
| `COORDINATES_COUNTRY_CENTROID` | −40 | Géolocalisation au centroïde France (~46.2°N, 2.2°E) |
| `COORDINATES_DEPARTMENT_CENTROID` | −30 | Géolocalisation au centroïde d'un département |
| `COORDINATE_UNCERTAINTY_MISSING` | −15 | `coordinateUncertaintyInMeters` absent |
| `COORDINATE_UNCERTAINTY_HIGH` | −10 | Incertitude spatiale > 10 km |
| `DATE_YEAR_INVALID` | −30 | Année future ou absente |
| `DATE_MONTH_MISSING` | −5 | Mois absent (année seule renseignée) |

Les centroïdes sont lus depuis `config/pipeline.yaml` — aucune valeur n'est codée en
dur dans le code source.

---

## Enrichissement spatial IGN

Après le contrôle qualité, chaque occurrence est croisée avec le réseau
hydrographique de la **BD TOPO IGN** via le WFS Géoplateforme.

| Paramètre | Valeur |
|---|---|
| Source | WFS IGN Géoplateforme (`data.geopf.fr`) |
| Couche | `BDTOPO_V3:cours_d_eau` |
| Méthode | Buffer 500 m en Lambert-93 (EPSG:2154), jointure spatiale `gpd.sjoin()` |
| Flag ajouté | `HABITAT_NO_WATER_NEARBY` (pénalité −20) |

**Note honnête sur le taux de 58,8 % :** la couche `cours_d_eau` de la BD TOPO
représente le réseau hydrographique linéaire (rivières, ruisseaux, canaux).
Les plans d'eau et les zones humides ne sont pas inclus dans cette couche — une
occurrence à 600 m d'un étang ne serait pas flaggée par la couche linéaire.
Ce taux élevé reflète les limites de la couche utilisée, pas une anomalie
biologique généralisée. Une version future pourrait intégrer `BDTOPO_V3:plan_d_eau`
pour réduire les faux positifs.

---

## Carte : taux d'occurrences sans cours d'eau à 500m

![Taux d'occurrences sans cours d'eau à 500m par département](docs/flag_water_choropleth.png)

Les départements clairs (façades atlantique et nord) correspondent aux zones à forte
densité hydrographique où les Odonates sont observés à proximité immédiate du réseau
hydrographique. Les zones foncées (Massif Central, Alpes) reflètent une dispersion
plus importante des observations par rapport au réseau BD TOPO — soit des milieux
humides diffus peu représentés dans la couche linéaire `cours_d_eau`, soit des
observations en altitude ou en milieu ouvert plus éloignées des cours d'eau cartographiés.

---

## Structure du projet

```
src/odonata_pipeline/
├── config.py       chargement .env + YAML
├── collect.py      API GBIF → Parquet brut
├── clean.py        déduplication, types, filtres
├── quality.py      flags SINP + score 0-100
├── enrich.py       enrichissement spatial IGN BDTOPO (WFS)
├── export.py       Darwin Core Archive (.zip)
└── mapping.py      carte choroplèthe + heatmap folium
```

---

## Tests

```bash
pytest --cov=odonata_pipeline --cov-report=term-missing
```

188 tests · couverture globale 75 % · aucun appel réseau réel (pygbif et WFS IGN mockés).
