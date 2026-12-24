import numpy as np
import pandas as pd
import os

from sklearn.model_selection import GridSearchCV, PredefinedSplit


def tune_hyperparameters(
    df_day,
    create_features,
    target,
    date,
    model,
    output_dir,
    n_neighbors_options=[3, 5, 7]
):

    all_results = []
    best_params_per_n = {}

    for n_neighbors in n_neighbors_options:

        # Create features
        df_features = create_features(
            df_day.copy(),
            n_neighbors
        )

        feature_cols = (
            [f"z{i}" for i in range(1, n_neighbors + 1)]
            + [f"d{i}" for i in range(1, n_neighbors + 1)]
            + ["elevation"]
        )

        # XGBoost parameter grid
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9]
        }

        # Predefined spatial CV
        test_fold = df_features["Fold"].values

        cv = PredefinedSplit(
            test_fold=test_fold
        )

        # Same methodology as RFSI
        grid = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            refit=True,
            return_train_score=False
        )

        grid.fit(
            df_features[feature_cols],
            df_features[target]
        )

        # Results
        results_df = pd.DataFrame(
            grid.cv_results_
        )

        results_df["rmse"] = (
            -results_df["mean_test_score"]
        )

        results_df["date"] = date
        results_df["n_neighbors"] = n_neighbors
        results_df["target"] = target

        results_df.rename(
            columns={
                "param_n_estimators": "n_estimators",
                "param_max_depth": "max_depth",
                "param_learning_rate": "learning_rate",
                "param_subsample": "subsample",
                "param_colsample_bytree": "colsample_bytree"
            },
            inplace=True
        )

        keep_cols = [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "rmse",
            "date",
            "n_neighbors",
            "target"
        ]

        results_df = results_df[keep_cols]

        all_results.append(
            results_df
        )

        # Best parameters for this N_NEIGHBORS
        best_idx = results_df[
            "rmse"
        ].idxmin()

        best_params_per_n[
            n_neighbors
        ] = results_df.loc[
            best_idx
        ].to_dict()

    # Combine results
    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    # Save CV results
    save_path = os.path.join(
        output_dir,
        "CV_all_results.csv"
    )

    write_header = not os.path.exists(
        save_path
    )

    final_results.to_csv(
        save_path,
        index=False,
        mode="a",
        header=write_header
    )

    print(
        f"Appended CV results for {date} → {save_path}"
    )

    # Best N_NEIGHBORS globally
    best_n_neighbors = min(
        best_params_per_n,
        key=lambda k:
        best_params_per_n[k]["rmse"]
    )

    best = best_params_per_n[
        best_n_neighbors
    ]

    # Only XGBoost model parameters
    best_params = {
        "n_estimators": int(
            best["n_estimators"]
        ),
        "max_depth": int(
            best["max_depth"]
        ),
        "learning_rate": float(
            best["learning_rate"]
        ),
        "subsample": float(
            best["subsample"]
        ),
        "colsample_bytree": float(
            best["colsample_bytree"]
        )
    }

    return best_params, best_n_neighbors
