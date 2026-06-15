from pathlib import Path
import time

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from feature_handler import build_feature_matrix, FEATURE_GROUP


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = Path("outputs")
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_MIN = 2
K_MAX = 10
RANDOM_STATE = 42


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()

    print("\n[INFO] A carregar features...")
    df, X, X_scaled, X_pca, meta, features = build_feature_matrix()

    metrics = []

    print("\n[INFO] A testar valores de K...")

    for k in range(K_MIN, K_MAX + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_
        silhouette = silhouette_score(X_scaled, labels)

        metrics.append({
            "k": k,
            "inertia": inertia,
            "silhouette": silhouette
        })

        print(
            f"K={k} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    metrics_df = pd.DataFrame(metrics)

    # Melhor K pela silhueta
    best_row = metrics_df.loc[metrics_df["silhouette"].idxmax()]
    best_k = int(best_row["k"])

    print("\n[INFO] Melhor K pela silhueta:", best_k)

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    final_labels = final_model.fit_predict(X_scaled)

    # ========================================================
    # RESULTADOS
    # ========================================================

    results = meta.copy()
    results["cluster"] = final_labels
    results["PCA1"] = X_pca[:, 0]
    results["PCA2"] = X_pca[:, 1]

    cluster_counts = (
        results["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    cluster_counts.columns = ["cluster", "n_registos"]

    X_with_cluster = X.copy()
    X_with_cluster["cluster"] = final_labels

    cluster_summary = (
        X_with_cluster
        .groupby("cluster")
        .mean(numeric_only=True)
        .reset_index()
    )

    runtime = time.time() - start_time

    summary = pd.DataFrame([{
        "algorithm": "KMeans",
        "feature_group": FEATURE_GROUP,
        "best_k": best_k,
        "best_silhouette": float(best_row["silhouette"]),
        "best_inertia": float(best_row["inertia"]),
        "n_features": len(features),
        "n_samples": len(X),
        "runtime_seconds": runtime
    }])

    # ========================================================
    # GUARDAR CSVs
    # ========================================================

    metrics_df.to_csv(
        RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_metrics.csv",
        index=False
    )

    results.to_csv(
        RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_clusters.csv",
        index=False
    )

    cluster_counts.to_csv(
        RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_cluster_counts.csv",
        index=False
    )

    cluster_summary.to_csv(
        RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_cluster_summary.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_summary.csv",
        index=False
    )

    # ========================================================
    # PLOT
    # ========================================================

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Cotovelo / Inércia
    axes[0].plot(
        metrics_df["k"],
        metrics_df["inertia"],
        marker="o"
    )
    axes[0].set_title("Método do Cotovelo")
    axes[0].set_xlabel("Número de clusters (K)")
    axes[0].set_ylabel("Inércia")
    axes[0].grid(True)

    # 2. Silhueta
    axes[1].plot(
        metrics_df["k"],
        metrics_df["silhouette"],
        marker="o"
    )
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Número de clusters (K)")
    axes[1].set_ylabel("Silhueta")
    axes[1].grid(True)

    # 3. PCA com clusters finais
    scatter = axes[2].scatter(
        results["PCA1"],
        results["PCA2"],
        c=results["cluster"],
        s=10,
        alpha=0.7
    )
    axes[2].set_title(f"Clusters K-Means em PCA 2D (K={best_k})")
    axes[2].set_xlabel("PCA1")
    axes[2].set_ylabel("PCA2")
    axes[2].grid(True)

    fig.colorbar(scatter, ax=axes[2], label="Cluster")

    plt.suptitle(f"K-Means — {FEATURE_GROUP}", fontsize=14)
    plt.tight_layout()

    plot_path = RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_plots.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    # ========================================================
    # PRINT FINAL
    # ========================================================

    print("\n=== K-MEANS CONCLUÍDO ===")
    print(f"Grupo: {FEATURE_GROUP}")
    print(f"Melhor K: {best_k}")
    print(f"Melhor Silhouette: {best_row['silhouette']:.4f}")
    print(f"Inércia no melhor K: {best_row['inertia']:.2f}")
    print(f"Features usadas: {len(features)}")
    print(f"Tempo: {runtime:.2f}s")

    print("\nOutputs guardados em:")
    print(RESULTS_DIR)
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()