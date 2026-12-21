import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = "data/processed/detector_dataset.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lgbm_passengers_15s.joblib")

CANDIDATE_FEATURES = [
    "det_id",
    "tls_id",
    "veh_count",
    "halting_count",
    "occupancy",
    "mean_speed",
    "jam_length_m",
    "bus_count",
    "tram_count",
    "passengers",
    "passengers_lag1",
    "passengers_lag2",
    "passengers_lag3",
]
CAT_COLS = ["det_id", "tls_id"]
TARGET_COL = "target_passengers_15s"


def train() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    feature_cols = [c for c in CANDIDATE_FEATURES if c in df.columns]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]

    for col in cat_cols:
        df[col] = df[col].astype("category")

    seeds = sorted(df["episode_seed"].unique())
    val_seed = seeds[1] if len(seeds) > 2 else seeds[-1]

    train_df = df[df["episode_seed"] != val_seed].copy()
    val_df = df[df["episode_seed"] == val_seed].copy()

    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COL]

    naive_pred = val_df["passengers"].values
    naive_mae = mean_absolute_error(y_val, naive_pred)

    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        min_child_samples=30,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    val_pred = np.clip(model.predict(X_val), 0.0, None)
    val_pred_filtered = np.where(val_pred < 2.0, 0.0, val_pred)

    lgbm_mae = mean_absolute_error(y_val, val_pred_filtered)
    lgbm_rmse = root_mean_squared_error(y_val, val_pred_filtered)

    print("=== LightGBM 15s Passenger Arrival Predictor (v2 - L1 + Noise Filter) ===")
    print(f"  Features   : {feature_cols}")
    print(f"  Train rows : {len(train_df)} | Val rows : {len(val_df)} (val_seed={val_seed})")
    print(f"  Naive MAE  : {naive_mae:.3f} passengers")
    print(f"  LGBM MAE   : {lgbm_mae:.3f} passengers")
    print(f"  LGBM RMSE  : {lgbm_rmse:.3f} passengers")

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "noise_threshold": 2.0,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    train()