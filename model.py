from asyncio import as_completed
from distutils.spawn import spawn
from unittest import result
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

DATA_DIR = "data"

def dnf(status):
    return status not in {"Finished", "+1 Lap", "+2 Laps", "+3 Laps", "+4 Laps", "+5 Laps"}

def build_features(results: pd.DataFrame) -> pd.DataFrame:
    results = results.copy().sort_values(["year", "round"]).reset_index(drop=True)
    results["dnf"] = results["status"].apply(dnf)

    results["roll3_finish"] = (
        results.groupby("driver_id")["finish"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    results["ctor_roll3_finish"] = (
        results.groupby("constructor_id")["finish"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    results["cum_pts"] = (
        results.groupby(["year", "driver_id"])["points"]
        .transform(lambda s: s.shift(1).cumsum().fillna(0))
    )

    results["champ_pos"] = (
        results.groupby(["year", "round"])["cum_pts"]
        .rank(ascending=False, method="min")
    )

    pts_max = results.groupby(["year", "round"])["cum_pts"].transform("max").replace(0,1)
    results["champ_pts_norm"] = results["cum_pts"] / pts_max

    results["hist_circuit_avg"] = (
        results.groupby(["driver_id", "circuit_id"])["finish"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )

    results["dnf_rate"] = (
        results.groupby("driver_id")["dnf"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )

    results["roll3_finish"] = results["roll3_finish"].fillna(results["finish"].mean())
    results["ctor_roll3_finish"] = results["ctor_roll3_finish"].fillna(results["finish"].mean())
    results["hist_circuit_avg"] = results["hist_circuit_avg"].fillna(15.0)
    results["dnf_rate"] = results["dnf_rate"].fillna(0.15)
    results["champ_pts_norm"] = results["champ_pts_norm"].fillna(0.0)
    results["champ_pos"] = results["champ_pos"].fillna(20)

    return results

def get_feature_cols():
    return ["grid", "champ_pos", "champ_pts_norm", "hist_avg_austria", "dnf_rate"]


def load_data():
    results = pd.read_parquet(f"{DATA_DIR}/austria_results.parquet")
    standings = pd.read_parquet(f"{DATA_DIR}/pre_austria_standings.parquet")
    standings_2026 = pd.read_parquet(f"{DATA_DIR}/standings_2026.parquet")
    quali_path = f"{DATA_DIR}/qualifying_20206.parquet"
    qualifying_2026 = pd.read_parquet(quali_path) if __import__("pathlib").Path(quali_path).exists() else pd.DataFrame()
    return results, standings, standings_2026, qualifying_2026


# Training

def train_and_evaluate(df: pd.DataFrame):
    feature_cols = get_feature_cols()

    train = df[df["year"] <= 2024].dropna(subset=feature_cols + ["finish"]).copy()
    test  = df[df["year"] >= 2025].dropna(subset=feature_cols + ["finish"]).copy()

    train = train.dropna(subset=feature_cols + ["finish"])
    test = test.dropna(subset=feature_cols + ["finish"])

    X_train = train[feature_cols].astype(float)
    y_train = train["finish"].astype(float)

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        seed=42,
    )
    model.fit(X_train, y_train)

    print("Test results by race:")
    all_pred, all_true = [], []
    for year in sorted(test["year"].unique()):
        subset = test[test["year"] == year]
        pred = model.predict(subset[feature_cols].astype(float))
        true = subset["finish"].values

        spearman, _ = spearmanr(pred, true)
        mae = mean_absolute_error(true, pred)
        top1_correct = subset.iloc[pred.argmin()]["driver_id"] == subset.loc[subset["finish"].idxmin(), "driver_id"]

        print(f"{year}: Spearman={spearman:.3f} MAE={mae:.2f}  Top-1={'correct' if top1_correct else 'missed'}")
        all_pred.extend(pred)
        all_true.extend(true)

    overall_spearman, _ = spearmanr(all_pred, all_true)
    overall_mae = mean_absolute_error(all_true, all_pred)
    print(f"Overall: Spearman={overall_spearman:.3f}, MAE={overall_mae:.2f}")

    return model


# Predict

def predict_2026(model: xgb.XGBRegressor, df_hist: pd.DataFrame, standings_2026: pd.DataFrame, qualifying_2026: pd.DataFrame):
    feature_cols = get_feature_cols()

    pts_max = standings_2026["champ_pts"].max()
    if pts_max == 0:
        pts_max = 1

    rows = []
    for _, entry in standings_2026.iterrows():
        driver_id = entry["driver_id"]

        driver_hist = df_hist[df_hist["driver_id"] == driver_id]["finish"]
        hist_avg = driver_hist.mean() if len(driver_hist) > 0 else 15.0

        driver_dnf = df_hist[df_hist["driver_id"] == driver_id]["dnf"] if "dnf" in df_hist.columns else pd.Series([])
        dnf_rate = driver_dnf.mean() if len(driver_dnf) > 0 else 0.15

        if not qualifying_2026.empty and driver_id in qualifying_2026["driver_id"].values:
            grid = int(qualifying_2026.loc[qualifying_2026["driver_id"] == driver_id, "quali_position"].iloc[0])
        else:
            grid = entry["champ_pos"]

        rows.append({
            "driver_id": driver_id,
            "grid": grid,
            "champ_pos": entry["champ_pos"],
            "champ_pts_norm": entry["champ_pts"] / pts_max,
            "hist_avg_austria": hist_avg,
            "dnf_rate": dnf_rate,
            "champ_pts": entry["champ_pts"],
        }) 

    pred_df = pd.DataFrame(rows)
    X = pred_df[feature_cols].astype(float)
    pred_df["predicted_finish"] = model.predict(X)
    pred_df["predicted_rank"] = pred_df["predicted_finish"].rank().astype(int)
    pred_df = pred_df.sort_values("predicted_finish")

    print("2026 Austrian GP prediction")
    print(f"{'Pos':<5} {'Driver':<18} {'Pred finish':<13} {'Champ pts':<11} {'Austria avg'}")
    for _, row in pred_df.iterrows():
        hist = df_hist[df_hist["driver_id"] == row["driver_id"]]["finish"]
        hist_str = f"{hist.mean():.1f}" if len(hist) > 0 else 'new'
        print(f"  {row['predicted_rank']:<3} {row['driver_id']:<18} {row['predicted_finish']:<13.1f}"
              f"{row['champ_pts']:<11.0f} {hist_str}")

if __name__ == "__main__":
    print("Loading data")
    results, standings, standings_2026, qualifying_2026 = load_data()

    print("Building features")
    df = build_features(results)

    print("Training XGBoost Model")
    model = train_and_evaluate(df)

    predict_2026(model, df, standings_2026, qualifying_2026)