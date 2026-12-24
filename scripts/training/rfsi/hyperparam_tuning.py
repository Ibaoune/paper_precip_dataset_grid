import numpy as np
import pandas as pd
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import mean_squared_error

def tune_hyperparameters(df_day, create_features, target, date, model, output_dir, n_neighbors_options=[3,5,7]):
    all_results = []
    best_params_per_n = {}  # stocke le meilleur pour chaque n_neighbors

    for n_neighbors in n_neighbors_options:
        # Générer les features pour n_neighbors
        df_features = create_features(df_day.copy(), n_neighbors)
        feature_cols = [f'z{i}' for i in range(1, n_neighbors+1)] + \
                       [f'd{i}' for i in range(1, n_neighbors+1)] + ['elevation']

        # Dynamic max_features (mtry)
        n_features = len(feature_cols)
        mtry_values = [
            max(1, int(n_features / 3)),
            max(1, int(n_features / 2)),
            max(1, int(2 * n_features / 3))
        ]

        # Parameter grid
        param_grid = {
            "n_estimators": [50, 100, 200, 500],
            "max_features": mtry_values,
            "min_samples_split": [2, 5, 10],
            "max_depth": [10, 20, 30],
        }

        # Predefined CV
        test_fold = df_features["Fold"].values
        cv = PredefinedSplit(test_fold=test_fold)

        # GridSearchCV
        
        grid = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            refit=True,
            return_train_score=False
        )

        grid.fit(df_features[feature_cols], df_features[target])

        # Collect results
        results_df = pd.DataFrame(grid.cv_results_)
        results_df["rmse"] = -results_df["mean_test_score"]
        results_df["date"] = date
        results_df["n_neighbors"] = n_neighbors

        # Keep only relevant columns
        # Renommer les colonnes pour correspondre à RandomForestRegressor
        results_df.rename(columns={
          "param_n_estimators": "n_estimators",
          "param_max_features": "max_features",
          "param_min_samples_split": "min_samples_split",
          "param_max_depth": "max_depth"
          }, inplace=True)

        # Maintenant keep_cols correspond aux colonnes existantes
        keep_cols = [
         "n_estimators",
         "max_features",
         "min_samples_split",
         "max_depth",
         "rmse",
         "date",
         "n_neighbors"
          ]
        results_df = results_df[keep_cols]
        all_results.append(results_df)

        # Stocker le meilleur pour ce n_neighbors
        best_idx = results_df["rmse"].idxmin()
        best_params_per_n[n_neighbors] = results_df.loc[best_idx].to_dict()

    # Concatenate all results
    final_results = pd.concat(all_results, ignore_index=True)

    # Stocker tous les résultats
    save_path = os.path.join(output_dir, "CV_all_results.csv")
    write_header = not os.path.exists(save_path)
    final_results.to_csv(save_path, index=False, mode="a", header=write_header)
    print(f"Appended CV results for {date} → {save_path}")

    # Trouver le meilleur n_neighbors global
    best_n_neighbors = min(best_params_per_n, key=lambda k: best_params_per_n[k]['rmse'])
    best_params = best_params_per_n[best_n_neighbors]

    return best_params, best_n_neighbors

