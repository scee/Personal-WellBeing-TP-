import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


DATASET_PATH = "../data/dataset_ml_final_context.xlsx"

FEATURE_GROUP = "PhysicalActivity"
# opções: DigitalBehaviour, PhysicalActivity, Context

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_dataset(path):
    path = Path(path)

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError(f"Formato não suportado: {path.suffix}")


def select_features(df, group):
    if group == "DigitalBehaviour":
        cols = [
            c for c in df.columns
            if c.startswith("Unlocks_")
            or c.startswith("Notif_")
            or c.startswith("ScreenTime_")
            or c in [
                "actiondash_unlocks_hour",
                "actiondash_notifications_hour",
                "actiondash_screen_time_min_hour",
                "actiondash_unlocks_day",
                "actiondash_notifications_day",
                "actiondash_screen_time_min_day",
            ]
        ]

    elif group == "PhysicalActivity":
        cols = [
            "heart_rate",
            "steps",
            "distance",
            "calories",
            "body_temp",
            "estimated_oxygen_variation",
            "sleep_score_overall_score",
            "sleep_score_deep_sleep_minutes",
            "sleep_score_sleep_time_minutes",
            "sleep_score_rem_sleep_percent",
            "sleep_score_resting_heart_rate",
            "daily_hrv_rmssd",
            "daily_hrv_nremhr",
            "daily_hrv_entropy",
        ]
        cols = [c for c in cols if c in df.columns]

    elif group == "Context":
        cols = [
            "context_mood_start_day",
            "context_stress_episode_day",
            "context_mood_end_day",
            "hour",
            "day_of_week",
            "is_weekend",
            "weather_temperature_avg_c",
            "weather_humidity_avg_pct",
            "weather_cloudiness_avg_pct",
            "weather_uv_index_avg",
            "weather_wind_speed_avg_ms",
            "weather_rain_total_mm",
        ]
        cols = [c for c in cols if c in df.columns]

    else:
        raise ValueError("Grupo inválido.")

    return cols


def build_feature_matrix():
    df = load_dataset(DATASET_PATH)

    feature_cols = select_features(df, FEATURE_GROUP)

    print("\nFeatures encontradas:")
    for c in feature_cols:
        print(" -", c)

    print("\nTotal:", len(feature_cols))

    if not feature_cols:
        raise ValueError("Nenhuma feature encontrada para este grupo.")

    X = df[feature_cols].copy()

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    nunique = X.nunique()
    X = X.loc[:, nunique > 1]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    meta_cols = [
        "epoch_id",
        "timestamp",
        "Dia_Sessao",
        "sleep_stage",
    ]

    existing_meta_cols = [c for c in meta_cols if c in df.columns]
    meta = df[existing_meta_cols].copy()

    pd.DataFrame(X_scaled, columns=X.columns).to_csv(
        OUTPUT_DIR / f"{FEATURE_GROUP}_scaled_features.csv",
        index=False
    )

    pd.DataFrame(
        {
            "PCA1": X_pca[:, 0],
            "PCA2": X_pca[:, 1],
        }
    ).to_csv(
        OUTPUT_DIR / f"{FEATURE_GROUP}_pca_2d.csv",
        index=False
    )

    pd.Series(X.columns).to_csv(
        OUTPUT_DIR / f"{FEATURE_GROUP}_selected_features.csv",
        index=False,
        header=["feature"]
    )

    meta.to_csv(
        OUTPUT_DIR / f"{FEATURE_GROUP}_meta.csv",
        index=False
    )

    return df, X, X_scaled, X_pca, meta, list(X.columns)


if __name__ == "__main__":
    df, X, X_scaled, X_pca, meta, features = build_feature_matrix()

    print("\nResumo final")
    print("Grupo:", FEATURE_GROUP)
    print("Features usadas:", len(features))
    print("X shape:", X.shape)
    print("X_scaled shape:", X_scaled.shape)
    print("PCA shape:", X_pca.shape)
    print("\nOutputs guardados em:", OUTPUT_DIR)