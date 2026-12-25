# EM-ENS-V1 — Chaîne ensembliste E-OBS / Cornes et al. (2018)

Ce répertoire accueille le développement progressif de la version ensembliste de la méthode **EM** (*E-OBS-style*) pour quantifier les incertitudes spatiales des précipitations journalières au Maroc selon Cornes et al. (2018), **sans intégrer l'altitude dans cette V1** (`features.use_elevation: false`).

La chaîne historique déterministe [scripts/training/eobs/](../eobs/) n'est pas modifiée et reste figée comme référence du manuscrit.

---

## Structure actuelle

```text
scripts/training/em_ensemble/
├── config.yaml                  # Configuration déclarative V1 (sans altitude, team_cleaned par défaut, complétude TPS 100 %)
├── grid.py                      # Grille native 0,1° (161 × 171 = 27 531 pixels, ordre C identique à eobs/ et eobs.nc)
├── prepare_data.py              # Préparation journalière, séparation physique/ERA5, exclusion validation, garde-fous stricts
├── monthly_totals.py            # Cumuls mensuels pour le fond TPS (mois complets, diagnostics incomplets séparés, chaîne journalière intacte)
├── tests/
│   ├── test_grid.py             # Tests synthétiques de la grille native (dimensions, coins, ordre 1D/2D et comparaison NetCDF)
│   ├── test_prepare_data.py     # Tests synthétiques de préparation, doublons, ERA5, validation et fenêtres vides
│   └── test_monthly_totals.py   # Tests synthétiques de cumuls mensuels, années bissextiles, mois secs/incomplets et copie indépendante journalière
└── README.md                    # Documentation des entrées V1, de la grille native, du fond mensuel et du pilote janvier 2014
```

### 1. `config.yaml`
Définit de manière déclarative et portable (sans aucun chemin absolu personnel ou spécifique au cluster) :
- le profil d'entrée par défaut **`team_cleaned`** (résolu via `${EM_TEAM_DATA_ROOT}`, `--external-root` ou remplacé par `--input-csv`) ainsi que les profils locaux relatifs (`local_cleaned`, `local_raw`) ;
- la désactivation explicite de l'altitude (`features.use_elevation: false`) ;
- la grille EM native (`21–37 °N`, `17 °W–0 °`, pas `0,1°`) et la période d'étude (`1979–2014`) ;
- les 10 pseudo-stations auxiliaires ERA5 (`A`–`J`, conservées lorsqu'elles sont présentes) et les 10 stations de validation indépendante (exclues à l'identique de `scripts/training/eobs/main.py`) ;
- la politique stricte de refus des doublons (`refuse_silent_duplicate_resolution: true`) ;
- la règle de sélection du fond mensuel TPS (`monthly_background.min_completeness_pct: 100.0`, `include_era5: true`) ;
- la configuration du mois pilote (`2014-01`) et de ses dates de référence.

### 2. `prepare_data.py`
Module de préparation et d'audit des observations journalières (sans altitude) :
- résout dynamiquement les chemins d'entrée (`--input-csv`, `--dataset`, `--external-root`, `${EM_TEAM_DATA_ROOT}`) ;
- contrôle le schéma (`Date`, `Station`, `Precipitation`, `Latitude`, `Longitude`), les valeurs nulles, les bornes physiques (`0–500 mm/j`) et l'emprise géographique ;
- exclut les 10 stations de validation indépendante ;
- conserve les 10 pseudo-stations ERA5 (`A`–`J`) lorsqu'elles sont présentes et distingue explicitement les deux catégories (`is_era5`, `station_type` = `"physical"` ou `"era5"`) ;
- vérifie l'unicité de `(Station, Date)` et `(Latitude, Longitude, Date)`, l'unicité des coordonnées par station et l'absence de partage de coordonnées entre identifiants distincts ;
- **refuse toute résolution silencieuse des doublons** (`DuplicateDataError`) et **bloque toute fenêtre vide** après filtrage temporel et exclusion des stations de validation (`DataIntegrityError`) en mode modélisation, tout en préservant les diagnostics complets en mode `--audit-only` ;
- n'affiche que des statistiques agrégées (aucun identifiant ni observation individuelle confidentielle en sortie console).

### 3. `monthly_totals.py`
Module de préparation des cumuls mensuels destinés au champ de fond mensuel TPS (sans exécuter l'interpolation TPS à ce stade et sans altitude) :
- réutilise directement `prepare_data.py` (conserve ERA5, exclut les 10 stations de validation, propage le refus strict des doublons et fenêtres vides) ;
- calcule le cumul mensuel en `mm` pour chaque couple `(Station, Year, Month)` et vérifie le nombre exact de jours calendaires via `calendar.monthrange` (**années bissextiles incluses**, ex. février = `29` jours en 2012/2000 et `28` jours en 2014/1900) ;
- retient dans `background_monthly` uniquement les station-mois vérifiant la règle de complétude configurable (**`100 %` par défaut**, modifiable via `monthly_background.min_completeness_pct` ou `--min-completeness-pct`) — les mois complets secs (`0 mm`) sont conservés ;
- conserve séparément dans `incomplete_diagnostics` les diagnostics détaillés de tous les station-mois exclus ;
- **ne supprime ni ne modifie aucune observation de la chaîne journalière** (`daily_data` reste strictement identique aux données préparées, y compris pour les stations dont le mois est incomplet pour le fond TPS).

### 4. `grid.py`
Module de génération et de validation de la grille native `0,1°` (sans altitude et sans changement de résolution) :
- lit `grid` dans `config.yaml` (`lat_min=21.0`, `lat_max=37.0`, `lon_min=-17.0`, `lon_max=0.0`, `resolution=0.1`) ;
- reproduit bit-à-bit les vecteurs `lats` (`161` points, `float64`), `lons` (`171` points, `float64`) et la matrice aplatie `coords_lat_lon` (`27 531 × 2`) de la chaîne historique `scripts/training/eobs/grid_generation.py` et du NetCDF `eobs.nc` ;
- garantit la bijection en ordre C (`reshape_to_2d` / `flatten_from_2d`) entre l'indice plat `k = i * 171 + j` et la cellule `(lat[i], lon[j])` (longitude variant le plus vite, latitude en indice externe), et expose une vue `coords_lon_lat` (`[lon, lat]`) pour les moteurs spatiaux ;
- fournit `compare_grid_to_netcdf` (et `--compare-nc` en CLI) pour vérifier l'égalité numérique exacte face à une grille NetCDF de référence.

---

## Entrées V1 et protocole pilote de janvier 2014

Aucune donnée observationnelle, fichier intermédiaire ou sortie HPC n'est versionné dans Git.

- **`team_cleaned`** (**défaut V1**, via `EM_TEAM_DATA_ROOT` ou `--external-root`) : version corrigée à `227` stations (`217` physiques + `10` pseudo-stations ERA5 `A`–`J`), `0` doublon `(Station, Date)`, `0` conflit de coordonnées.
- **`local_cleaned`** (`data/intermediate/stations/ABH_cleaned.csv`, copie historique locale) : `217` identifiants physiques, `0` point ERA5, `1` identifiant dupliqué sur deux sites distants (`10 701` lignes en excès sur 1979–2014). Bloqué en mode strict (`DuplicateDataError`) et inspectable uniquement via `--audit-only`.

### Journées pilotes (`2014-01`)
- **`2014-01-12`** : régime faible (`5–10` sites humides) ;
- **`2014-01-27`** : régime intermédiaire (`50–70` sites humides) ;
- **`2014-01-17`** et **`2014-01-18`** : régimes étendus (`> 150` sites humides).

### Commandes d'exécution (tests et préparation uniquement)

```bash
# 1. Suite complète de tests synthétiques (grid + prepare_data + monthly_totals)
conda run -n gridded_dataset python -m unittest discover \
    -s scripts/training/em_ensemble/tests -v

# 2. Validation de la grille native 0,1° (et comparaison optionnelle avec eobs.nc)
conda run -n gridded_dataset python scripts/training/em_ensemble/grid.py \
    --compare-nc data/generated/interpolation_output/eobs.nc

# 3. Préparation journalière — pilote janvier 2014 (team_cleaned par défaut)
export EM_TEAM_DATA_ROOT="/path/to/corrected_dataset_project_root"
conda run -n gridded_dataset python scripts/training/em_ensemble/prepare_data.py \
    --year 2014 --month 1 \
    --highlight-dates 2014-01-12 2014-01-17 2014-01-18 2014-01-27

# 4. Cumuls mensuels pour le fond TPS — pilote janvier 2014 (complétude 100 % par défaut)
conda run -n gridded_dataset python scripts/training/em_ensemble/monthly_totals.py \
    --year 2014 --month 1

# 5. Surcharge optionnelle du seuil de complétude pour étude de sensibilité
conda run -n gridded_dataset python scripts/training/em_ensemble/monthly_totals.py \
    --year 2014 --month 1 --min-completeness-pct 80.0
```
