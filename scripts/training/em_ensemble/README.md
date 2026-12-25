# EM-ENS-V1 — Chaîne ensembliste E-OBS / Cornes et al. (2018)

Ce répertoire accueille le développement progressif de la version ensembliste de la méthode **EM** (*E-OBS-style*) pour quantifier les incertitudes spatiales des précipitations journalières au Maroc selon Cornes et al. (2018), **sans intégrer l'altitude dans cette V1** (`features.use_elevation: false`).

La chaîne historique déterministe [scripts/training/eobs/](../eobs/) n'est pas modifiée et reste figée comme référence du manuscrit.

---

## Structure actuelle (préparation et validation des entrées)

```text
scripts/training/em_ensemble/
├── config.yaml       # Configuration déclarative V1 (chemins configurables, grille, contrôles stricts, pilote 2014-01)
├── prepare_data.py   # Chargement, séparation physique/ERA5, exclusion validation, contrôles d'intégrité et diagnostics
└── README.md         # Documentation des entrées V1 et du protocole pilote de janvier 2014
```

### 1. `config.yaml`
Définit de manière déclarative et portable (sans aucun chemin absolu personnel ou spécifique au cluster) :
- les profils de chemins d'entrée relatifs au projet (`local_cleaned`, `local_raw`) et externes configurables via la variable d'environnement `EM_TEAM_DATA_ROOT` (`team_cleaned`, `team_raw`) ou remplacés par `--external-root` / `--input-csv` ;
- la désactivation explicite de l'altitude (`features.use_elevation: false`) ;
- la grille EM native (`21–37 °N`, `17 °W–0 °`, pas `0,1°`) et la période d'étude (`1979–2014`) ;
- les 10 pseudo-stations auxiliaires ERA5 (`A`–`J`, conservées lorsqu'elles sont présentes) et les 10 stations réservées à la validation indépendante (exclues à l'identique de `scripts/training/eobs/main.py`) ;
- la politique stricte de refus des doublons (`refuse_silent_duplicate_resolution: true`) et les seuils de diagnostic de complétude mensuelle ;
- la configuration du mois pilote (`2014-01`) et de ses dates de référence.

### 2. `prepare_data.py`
Module de préparation et d'audit des observations journalières (sans altitude) :
- résout dynamiquement les chemins d'entrée (`--input-csv`, `--dataset`, `--external-root`, `${EM_TEAM_DATA_ROOT}`) ;
- contrôle le schéma (`Date`, `Station`, `Precipitation`, `Latitude`, `Longitude`), les valeurs nulles, les bornes physiques (`0–500 mm/j`) et l'emprise géographique ;
- exclut les 10 stations de validation indépendante ;
- conserve les 10 pseudo-stations ERA5 (`A`–`J`) lorsqu'elles sont présentes et distingue explicitement les deux catégories (`is_era5`, `station_type` = `"physical"` ou `"era5"`) ;
- vérifie l'unicité de `(Station, Date)` et `(Latitude, Longitude, Date)`, l'unicité des coordonnées par station et l'absence de partage de coordonnées entre identifiants distincts ;
- **refuse toute résolution silencieuse des doublons** : en mode normal (`prepare_em_data()`), tout doublon ou conflit de coordonnées lève explicitement `DuplicateDataError` sans supprimer ni modifier aucune observation ;
- calcule les effectifs quotidiens disponibles et humides (`> 0 mm`, séparés physique/ERA5) ainsi que les diagnostics de complétude mensuelle ;
- n'affiche que des statistiques agrégées (aucun identifiant ni observation individuelle confidentielle en sortie console).

---

## Entrées V1 et protocole pilote de janvier 2014

Aucune donnée observationnelle, fichier intermédiaire ou sortie HPC n'est versionné dans Git. Deux jeux d'entrée distincts peuvent être testés **sans jamais les mélanger** :

- **`team_cleaned`** (recommandé pour V1 via `EM_TEAM_DATA_ROOT` ou `--external-root`) : version corrigée à `227` stations (`217` physiques + `10` pseudo-stations ERA5 `A`–`J`), `0` doublon `(Station, Date)`, `0` conflit de coordonnées. Passe le mode strict de `prepare_data.py`.
- **`local_cleaned`** (`data/intermediate/stations/ABH_cleaned.csv`, copie historique locale) : `217` identifiants physiques, `0` point ERA5, et `1` identifiant dupliqué sur deux sites distants (`10 701` lignes en excès sur 1979–2014, `31` en janvier 2014). Bloqué en mode strict par `DuplicateDataError` ; inspectable uniquement en lecture seule via `--audit-only`.

### Journées pilotes retenues (`2014-01`)
Le mois de **janvier 2014** regroupe à densité quasi maximale les trois régimes de couverture humide visés pour les essais V1 :
- **`2014-01-12`** : régime faible (`5–10` sites humides) ;
- **`2014-01-27`** : régime intermédiaire (`50–70` sites humides) ;
- **`2014-01-17`** et **`2014-01-18`** : régimes étendus (`> 150` sites humides, intensité modérée puis forte).

### Commandes de vérification (préparation uniquement)

```bash
# 1. Jeu corrigé (team_cleaned) en mode strict — succès attendu (exit 0)
export EM_TEAM_DATA_ROOT="/path/to/corrected_dataset_project_root"
conda run -n gridded_dataset python scripts/training/em_ensemble/prepare_data.py \
    --dataset team_cleaned \
    --year 2014 --month 1 \
    --highlight-dates 2014-01-12 2014-01-17 2014-01-18 2014-01-27

# 2. Copie locale (local_cleaned) en mode strict — DuplicateDataError attendu
conda run -n gridded_dataset python scripts/training/em_ensemble/prepare_data.py \
    --dataset local_cleaned \
    --year 2014 --month 1

# 3. Copie locale en mode audit lecture seule (exit 2, zéro déduplication silencieuse)
conda run -n gridded_dataset python scripts/training/em_ensemble/prepare_data.py \
    --dataset local_cleaned \
    --year 2014 --month 1 \
    --highlight-dates 2014-01-12 2014-01-17 2014-01-18 2014-01-27 \
    --audit-only

# 4. Chemin CSV explicite (sans variable d'environnement)
conda run -n gridded_dataset python scripts/training/em_ensemble/prepare_data.py \
    --input-csv /path/to/ABH_cleaned.csv \
    --year 2014 --month 1
```
