# EM-ENS-V1 — Chaîne ensembliste E-OBS / Cornes et al. (2018)

## 1. Objectif scientifique

Ce répertoire développe la chaîne ensembliste **EM-ENS-V1** (*E-OBS-style*) dédiée à la spatialisation et à la quantification des incertitudes des précipitations journalières au Maroc sur la période `1979–2014`, selon l'architecture méthodologique de Cornes et al. (2018).

Conformément à la décomposition en deux niveaux de l'approche E-OBS, la présente étape construit et valide exclusivement le **champ de fond mensuel (*monthly background*)** par **full 2D Thin-Plate Spline (TPS)**, **sans intégrer l'altitude dans cette V1** (`features.use_elevation: false`) et **sans transformation racine carrée** (`monthly_background.transform: "none"`). L'interpolation de l'occurrence, le modèle GAM journalier des anomalies et les simulations conditionnelles restent volontairement hors périmètre tant que le champ de fond mensuel pilote (`2014-01`) n'est pas scientifiquement validé.

La chaîne déterministe historique [scripts/training/eobs/](../eobs/) n'est pas modifiée et reste figée comme référence du manuscrit.

---

## 2. Référence bibliographique

Cornes, R. C., van der Schrier, G., van den Besselaar, E. J. M., & Jones, P. D. (2018). An Ensemble Version of the E-OBS Temperature and Precipitation Data Sets. *Journal of Geophysical Research: Atmospheres*, 123(17), 9391–9409. https://doi.org/10.1029/2017JD028200

---

## 3. Formulation mathématique de la full 2D TPS

Pour un mois donné disposant de $n$ sites complets aux coordonnées géographiques $\mathbf{x}_i = (\text{lon}_i, \text{lat}_i) \in \mathbb{R}^2$ et aux cumuls mensuels observés $y_i$ (en `mm/month`), la spline plaque mince bidimensionnelle d'ordre $m = 2$ minimise la fonctionnelle pénalisée :

$$\min_{f \in \mathcal{H}_2} \left\{ \frac{1}{n} \sum_{i=1}^{n} \bigl(y_i - f(\mathbf{x}_i)\bigr)^2 + \lambda \, J_2(f) \right\}$$

où l'énergie de courbure (*bending energy*) bidimensionnelle d'ordre $m = 2$ s'écrit :

$$J_2(f) = \iint_{\mathbb{R}^2} \left[ \left(\frac{\partial^2 f}{\partial x_1^2}\right)^2 + 2 \left(\frac{\partial^2 f}{\partial x_1 \partial x_2}\right)^2 + \left(\frac{\partial^2 f}{\partial x_2^2}\right)^2 \right] dx_1 \, dx_2$$

La solution exacte (*full TPS*, sans troncature de rang ni sous-échantillonnage de nœuds) admet la représentation unique :

$$\hat{f}(\mathbf{x}) = d_0 + d_1 x_1 + d_2 x_2 + \sum_{i=1}^{n} c_i \, \eta\bigl(\|\mathbf{x} - \mathbf{x}_i\|_2\bigr), \qquad \eta(r) = \frac{1}{8\pi} r^2 \ln(r)$$

avec $\eta(0) = 0$, un espace nul polynomial affine de dimension $n_t = \binom{m + d - 1}{d} = 3$ en dimension $d = 2$, et les contraintes d'orthogonalité $\sum_{i=1}^{n} c_i = \sum_{i=1}^{n} c_i x_{i,1} = \sum_{i=1}^{n} c_i x_{i,2} = 0$. En notation matricielle, le vecteur ajusté aux sites s'écrit $\hat{\mathbf{y}} = A(\lambda)\mathbf{y}$, où $A(\lambda)$ est la matrice de lissage (*hat matrix*) et $\operatorname{EDF}(\lambda) = \operatorname{tr}\bigl(A(\lambda)\bigr)$ le nombre effectif de degrés de liberté.

---

## 4. Paramètres et sélection automatique du lissage (GCV)

### Paramètres configurés (`config.yaml` → `monthly_background.tps`)

| Paramètre | Valeur V1 | Rôle technique |
| :--- | :--- | :--- |
| `engine` | `fields::Tps` | Full 2D TPS exacte en R (`fields 16.3`, R `4.4.2`, module EasyBuild `R-bundle-CRAN/2024.11-foss-2024a`). |
| `m` | `2` | Ordre de dérivation de la pénalité de courbure ($p = 2m - d = 2$, espace nul $n_t = 3$). |
| `method` / `GCV` | `"GCV"` / `TRUE` | Sélection automatique de $\lambda$ par validation croisée généralisée. |
| `lambda` | `null` | Aucun lissage fixé manuellement ; estimation automatique par GCV. |
| `cost` | `1.1` | Facteur d'inflation GCV contre le sous-lissage. |
| `scale_type` | `"unscaled"` | Désactive la normalisation par axe `[0, 1]` par défaut de `fields::Tps` (`x.center = [0, 0]`, `x.scale = [1, 1]`). |
| `lon_lat` | `false` | Distance euclidienne directe sur `(Longitude, Latitude)` en degrés décimaux. |
| `coordinate_order` | `["Longitude", "Latitude"]` | Ordre explicite vérifié de bout en bout entre Python et R. |
| `transform` | `"none"` | Interpolation directe des cumuls mensuels en `mm/month` (aucune racine carrée). |
| `use_elevation` | `false` | Aucune covariable altitudinale dans EM-ENS-V1. |
| `clamp_negative_to_zero` | `true` | Conservation séparée des champs bruts (`raw`) et bornés à zéro (`nonneg = max(0, raw)`). |

### Sélection du lissage GCV dans `fields 16.3` et distinction `gcv_score` / `tau_hat_gcv`

Dans `fields:::Krig.fgcv`, le critère GCV pénalisé minimisé en fonction de $\lambda$ (`gcv_score`, exprimé en `(mm/month)²`) vaut :

$$\mathrm{GCV}_{\text{fields}}(\lambda) = \frac{\mathrm{MSE}(\lambda)}{\left[ 1 - \dfrac{\text{cost} \cdot \bigl(\operatorname{tr}(A_\lambda) - n_t - \text{offset}\bigr) + n_t}{n} \right]^2}$$

avec $n_t = 3$ et `offset = 0`. L'optimiseur `fields:::KrigFindLambda` évalue d'abord une grille de `200` valeurs couvrant $\operatorname{tr}(A_\lambda) \in [n_t + 0{,}001,\; 0{,}95\,n]$, puis applique un raffinement local autour du minimum intérieur ; tout minimum atteint en bordure est signalé explicitement via `fit$warningTable`.

Deux diagnostics distincts sont extraits et **ne doivent pas être confondus** :

- **`gcv_score`** (`(mm/month)²`) : valeur minimale du critère $\mathrm{GCV}_{\text{fields}}(\hat{\lambda})$ ci-dessus, utilisée pour sélectionner $\hat{\lambda}$ (sensible au facteur `cost = 1.1`).
- **`tau_hat_gcv`** (`mm/month`) : estimation de l'écart-type du bruit résiduel (pépite) associée à $\hat{\lambda}$, calculée dans `fields:::KrigFindLambda` via `sqrt(Krig.fs2hat(lambda, info))` :

$$\hat{\tau}_{\mathrm{GCV}} = \sqrt{\frac{\mathrm{RSS}(\hat{\lambda})}{n - \operatorname{tr}(A_{\hat{\lambda}})}}$$

Cette grandeur est homogène aux précipitations (`mm/month`) et correspond à la racine de la variance résiduelle corrigée des degrés de liberté effectifs $\operatorname{EDF} = \operatorname{tr}(A_{\hat{\lambda}})$ (distincte de $\sqrt{\mathrm{GCV}_{\text{fields}}(\hat{\lambda})}$).

### Justification et limites du choix `cost = 1.1` et du paramétrage V1

- **Justification de `cost = 1.1` :** la GCV standard (`cost = 1.0`) tend occasionnellement à sous-lisser les surfaces de précipitations en présence de gradients forts ou de regroupements de stations. Le facteur d'inflation `1.1` suit le principe de Cornes et al. (2018) afin de favoriser une surface de fond mensuelle plus lisse et plus stable.
- **Distinction mathématique `fields` (`cost`) vs `mgcv` (`gamma`) :** dans `fields::Tps`, `cost = 1.1` gonfle uniquement les degrés de liberté non paramétriques $\operatorname{tr}(A_\lambda) - n_t$, alors que `mgcv::gam(..., gamma = 1.1)` gonfle la totalité de $\operatorname{tr}(A_\lambda)$ (espace nul linéaire inclus), soit une différence de $+0{,}3$ au dénominateur en 2D.
- **Limites explicites de la V1 (assumées pour cette étape de référence) :**
  1. **Coordonnées en degrés non projetées (`lon.lat = FALSE`, `scale.type = "unscaled"`) :** la métrique euclidienne en degrés introduit une compression zonale $\cos(\text{lat}) \approx 0{,}81\text{–}0{,}93$ sur le Maroc ; une comparaison avec une projection métrique en km (`pyproj`) ou `lon.lat = TRUE, scale.type = "unscaled"` pourra être conduite en sensibilité.
  2. **Absence d'altitude :** les gradients orographiques (Rif, Moyen Atlas, Haut Atlas) ne sont pas expliqués explicitement dans cette V1 et se reflètent dans les résidus locaux.
  3. **Extrapolation négative :** une TPS non contrainte peut extrapoler des valeurs négatives loin du réseau de stations (notamment hors Maroc sur l'océan Atlantique et les marges arides) ; les sorties conservent séparément les prédictions brutes (`raw`) et les prédictions seuillées à zéro (`nonneg`).
  4. **Absence de transformation racine carrée :** l'ajustement direct en `mm/month` facilite l'audit physique initial mais n'atténue pas l'hétéroscédasticité entre le Nord humide et le Sud aride.

---

## 5. Architecture du module

```text
scripts/training/em_ensemble/
├── config.yaml                  # Configuration déclarative V1 (entrées, grille 0,1°, complétude 100 %, full TPS sans altitude)
├── prepare_data.py              # Préparation journalière, séparation physique/ERA5, exclusion validation, garde-fous stricts
├── monthly_totals.py            # Cumuls mensuels pour le fond TPS (règle 100 % bissextiles incluses, chaîne journalière intacte)
├── grid.py                      # Grille native 0,1° (161 × 171 = 27 531 pixels, ordre C identique à eobs/ et eobs.nc)
├── background.R                 # Moteur R fields::Tps (ajustement GCV, prédictions stations + grille, diagnostics complets)
├── background.py                # Orchestrateur Python réutilisant monthly_totals.py et grid.py, vérifications et exports hors Git
├── clipping_diagnostics.py      # Diagnostics disjoints par région administrative des valeurs négatives et du seuillage (nonneg - raw)
├── compare_tps.py               # Comparaison contrôlée entre ThinPlateSpline historique (lecture seule) et fields::Tps sur entrées identiques
├── plot_background.py           # Figures diagnostiques standardisées F01–F07 (PNG 300 dpi + PDF regroupé)
├── tests/
│   ├── test_prepare_data.py     # Tests synthétiques de préparation, doublons, ERA5, validation et fenêtres vides
│   ├── test_monthly_totals.py   # Tests synthétiques de cumuls mensuels, années bissextiles et copie indépendante journalière
│   ├── test_grid.py             # Tests synthétiques de la grille native (dimensions, coins, ordre 1D/2D et NetCDF)
│   ├── test_background.py       # Tests synthétiques de la TPS mensuelle (ordre spatial, négatifs, reproductibilité, validation)
│   └── test_compare_tps.py      # Tests synthétiques de comparaison contrôlée (identité des entrées, différences) et seuillage régional
└── README.md                    # Documentation méthodologique et reproductibilité
```

---

## 6. Entrées et sorties

### Entrées (non versionnées dans Git)

- **`team_cleaned`** (**profil par défaut**, résolu via `${EM_TEAM_DATA_ROOT}`, `--external-root` ou `--input-csv`) : version corrigée à `227` stations (`217` physiques + `10` pseudo-stations ERA5 `A`–`J`), `0` doublon `(Station, Date)`, `0` conflit de coordonnées. Les `10` stations de validation indépendante sont exclues à l'identique de `scripts/training/eobs/main.py`.
- **`local_cleaned`** (`data/intermediate/stations/ABH_cleaned.csv`) : copie historique locale à `217` identifiants physiques (`0` ERA5, `1` identifiant dupliqué) ; bloquée en mode modélisation (`DuplicateDataError`), inspectable uniquement via `--audit-only`.
- **Frontières marocaines :** `data/raw/boundaries/DA_12Region_Shapefiles/DA_REGIONS_12R.shp`.

### Sorties EM-ENS-V1 (répertoire dédié hors Git, ignoré via `data/*`)

Pour un mois `(YYYY, MM)` (ex. pilote `2014_01`), `background.py` et `plot_background.py` enregistrent respectivement :

- **`data/generated/em_ensemble_v1/monthly_background/YYYY_MM/` :**
  - `em_ens_v1_monthly_tps_background_YYYY_MM.nc` : NetCDF4 sur la grille native `(lat=161, lon=171)` contenant `precip_background_raw`, `precip_background_nonneg` (en `mm/month`) et `is_negative_raw` ;
  - `station_diagnostics_YYYY_MM.csv` : prédictions brutes et non négatives aux coordonnées de tous les sites disponibles du mois (stations complètes + stations à mois incomplets), et résidus `observed - fitted` pour les stations complètes d'ajustement ;
  - `model_parameters_YYYY_MM.json` : versions R/`fields`, paramètres TPS, $\lambda$, EDF, `gcv_score`, `tau_hat_gcv`, table de bordure `warningTable`, avertissements R, écart `fit` vs `predict`, temps de calcul ;
  - `summary_statistics_YYYY_MM.json` : statistiques agrégées anonymes de la grille (brut et non négatif, percentiles, pixels négatifs), métriques d'ajustement *in-sample* (total, physiques, ERA5), définitions explicites de `gcv_score` et `tau_hat_gcv`, et résumé des prédictions aux sites incomplets ;
  - `clipping_by_region_YYYY_MM.csv` : quantification par région administrative marocaine (partition disjointe des `12` régions en WGS84 + total Maroc) du nombre et pourcentage de pixels négatifs, minimum brut, correction moyenne et maximale (`nonneg - raw`), et variation de la moyenne régionale ;
  - `tps_comparison_summary_YYYY_MM.csv`, `tps_comparison_report_YYYY_MM.json` et `em_ens_v1_tps_comparison_YYYY_MM.nc` : comparaison contrôlée (brut et non négatif séparément) entre la TPS historique (`scripts/training/eobs/Interpolation_methods.py`, réutilisée en lecture seule) et la TPS lissée par GCV (`fields::Tps`) sur des entrées strictement identiques (sans jamais utiliser les NetCDF historiques dont les entrées diffèrent).
- **`data/generated/em_ensemble_v1/figures/monthly_background_YYYY_MM/` :**
  - `F01_observed_monthly_precipitation_YYYY_MM.png` (300 dpi) ;
  - `F02_tps_monthly_precipitation_background_YYYY_MM.png` (300 dpi) ;
  - `F03_observed_and_interpolated_monthly_precipitation_YYYY_MM.png` (comparaison côte à côte sur échelle commune, 300 dpi) ;
  - `F03_overlay_observed_and_interpolated_monthly_precipitation_YYYY_MM.png` (diagnostic en superposition conservé, 300 dpi) ;
  - `F04_observed_vs_fitted_monthly_precipitation_YYYY_MM.png` (diagonale 1:1 et métriques *in-sample*, 300 dpi) ;
  - `F05_spatial_distribution_tps_residuals_YYYY_MM.png` (résidus *in-sample*, palette divergente centrée sur zéro, 300 dpi) ;
  - `F06_negative_tps_and_clipping_diagnostics_YYYY_MM.png` (3 panneaux masqués au Maroc : brut avec négatifs identifiés, non négatif, ajustement `nonneg - raw`, 300 dpi) ;
  - `F07_tps_engine_comparison_YYYY_MM.png` (3 panneaux masqués au Maroc : TPS historique, TPS GCV, différence `GCV − Original`, 300 dpi) ;
  - `EM_ENS_V1_monthly_tps_diagnostics_YYYY_MM.pdf` (PDF regroupant l'ensemble des figures `F01`–`F07`).

---

## 7. Commandes de reproduction

```bash
# 1. Suite complète de tests automatisés sur données synthétiques
conda run -n gridded_dataset python -m unittest discover \
    -s scripts/training/em_ensemble/tests -v

# 2. Validation de la grille native 0,1° (comparaison bit-à-bit avec eobs.nc)
conda run -n gridded_dataset python scripts/training/em_ensemble/grid.py \
    --compare-nc data/generated/interpolation_output/eobs.nc

# 3. Définir la racine du jeu de données corrigé (hors Git)
export EM_TEAM_DATA_ROOT="/path/to/corrected_dataset_project_root"

# 4. Préparation journalière et cumuls mensuels — pilote janvier 2014
conda run -n gridded_dataset python scripts/training/em_ensemble/prepare_data.py \
    --year 2014 --month 1 \
    --highlight-dates 2014-01-12 2014-01-17 2014-01-18 2014-01-27

conda run -n gridded_dataset python scripts/training/em_ensemble/monthly_totals.py \
    --year 2014 --month 1

# 5. Ajustement du background mensuel TPS (R fields::Tps via R-bundle-CRAN/2024.11-foss-2024a)
conda run -n gridded_dataset python scripts/training/em_ensemble/background.py \
    --year 2014 --month 1

# 6. Comparaison contrôlée TPS historique (eobs) vs TPS GCV (fields) sur entrées identiques
conda run -n gridded_dataset python scripts/training/em_ensemble/compare_tps.py \
    --year 2014 --month 1

# 7. Génération des figures diagnostiques F01–F07 (PNG 300 dpi + PDF regroupé) et CSV régional
conda run -n gridded_dataset python scripts/training/em_ensemble/plot_background.py \
    --year 2014 --month 1
```

---

## 8. Protocole de validation du pilote (`2014-01`)

1. **Intégrité des entrées :** vérifier l'absence de doublons, la conservation des `10` points ERA5 (`A`–`J`), l'exclusion des stations de validation indépendante, la sélection exclusive des `204` station-mois complets (`194` physiques + `10` ERA5) pour l'ajustement TPS, et la préservation intégrale des observations journalières (y compris celles des `5` stations à mois incomplets).
2. **Stabilité numérique de la GCV :** contrôler que $\lambda$ est un optimum intérieur (`boundary_optimum = false`, `refine = true`), sans avertissement numérique R, avec un nombre effectif de degrés de liberté $\operatorname{EDF}$ physiquement cohérent ($n_t < \operatorname{EDF} < n$), une distinction nette entre `gcv_score` (`(mm/month)²`) et `tau_hat_gcv` (`mm/month`), et une cohérence exacte entre `fit$fitted.values` et `predict(fit, x)`.
3. **Diagnostic du seuillage à zéro (`F06` et CSV régional) :** vérifier la bijection `(lat, lon)` sur les `161 × 171 = 27 531` pixels, localiser les zones négatives brutes au Maroc et quantifier par région administrative l'ajustement `nonneg - raw` et la variation de moyenne régionale, sans modifier la règle de correction `max(0, raw)`.
4. **Comparaison contrôlée avec la TPS historique (`F07` et CSV comparatif) :** appliquer la classe `ThinPlateSpline` de `scripts/training/eobs/Interpolation_methods.py` (interpolateur RBF exact sans espace nul polynomial ni sélection GCV, $\operatorname{EDF} \approx n$) et `fields::Tps` (`cost = 1.1`) sur des entrées strictement identiques (empreinte SHA-256 vérifiée), en comparant séparément les champs bruts et non négatifs (sans recours aux NetCDF historiques dont les stations d'entrée diffèrent).
5. **Distinction stricte ajustement vs validation indépendante :** les métriques calculées sur les `204` stations complètes (`RMSE`, `MAE`, biais, corrélation $r$, $R^2$ et figures `F04`–`F05`) constituent exclusivement des **diagnostics d'ajustement *in-sample***, et **non** une validation indépendante. L'évaluation hors échantillon est réservée aux `10` stations de validation maintenues strictement exclues de toute étape d'ajustement.
6. **Inspection visuelle (`F01`–`F07`) :** inspecter le PDF regroupé afin de valider scientifiquement le fond mensuel avant d'engager les étapes ultérieures (occurrence, anomalies journalières GAM, simulations conditionnelles).
