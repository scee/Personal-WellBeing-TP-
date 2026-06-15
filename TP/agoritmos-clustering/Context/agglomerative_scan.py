from pathlib import Path
import time

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from feature_handler import build_feature_matrix, FEATURE_GROUP


OUTPUT_DIR = Path("outputs")
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_MIN = 2
K_MAX = 10


def main():
    start_time = time.time()

    print("\n[INFO] A carregar features...")
    df, X, X_scaled, X_pca, meta, features = build_feature_matrix()

    metrics = []

    print("\n[INFO] A testar valores de K...")

    for k in range(K_MIN, K_MAX + 1):

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        labels = model.fit_predict(X_scaled)

        silhouette = silhouette_score(X_scaled, labels)

        metrics.append({
            "k": k,
            "silhouette": silhouette
        })

        print(
            f"K={k} | "
            f"Silhouette={silhouette:.4f}"
        )

    metrics_df = pd.DataFrame(metrics)

    best_row = metrics_df.loc[
        metrics_df["silhouette"].idxmax()
    ]

    best_k = int(best_row["k"])

    print("\n[INFO] Melhor K:", best_k)

    final_model = AgglomerativeClustering(
        n_clusters=best_k,
        linkage="ward"
    )

    final_labels = final_model.fit_predict(X_scaled)

    # ====================================================
    # RESULTADOS
    # ====================================================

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

    cluster_counts.columns = [
        "cluster",
        "n_registos"
    ]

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
        "algorithm": "Agglomerative",
        "feature_group": FEATURE_GROUP,
        "best_k": best_k,
        "best_silhouette": float(best_row["silhouette"]),
        "n_features": len(features),
        "n_samples": len(X),
        "runtime_seconds": runtime
    }])

    # ====================================================
    # CSV
    # ====================================================

    metrics_df.to_csv(
        RESULTS_DIR /
        f"{FEATURE_GROUP}_agglomerative_metrics.csv",
        index=False
    )

    results.to_csv(
        RESULTS_DIR /
        f"{FEATURE_GROUP}_agglomerative_clusters.csv",
        index=False
    )

    cluster_counts.to_csv(
        RESULTS_DIR /
        f"{FEATURE_GROUP}_agglomerative_cluster_counts.csv",
        index=False
    )

    cluster_summary.to_csv(
        RESULTS_DIR /
        f"{FEATURE_GROUP}_agglomerative_cluster_summary.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR /
        f"{FEATURE_GROUP}_agglomerative_summary.csv",
        index=False
    )

    # ====================================================
    # PLOTS
    # ====================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    # Silhouette

    axes[0].plot(
        metrics_df["k"],
        metrics_df["silhouette"],
        marker="o"
    )

    axes[0].set_title(
        "Silhouette Score"
    )

    axes[0].set_xlabel(
        "Número de clusters (K)"
    )

    axes[0].set_ylabel(
        "Silhouette"
    )

    axes[0].grid(True)

    # PCA

    scatter = axes[1].scatter(
        results["PCA1"],
        results["PCA2"],
        c=results["cluster"],
        s=10,
        alpha=0.7
    )

    axes[1].set_title(
        f"Agglomerative em PCA 2D (K={best_k})"
    )

    axes[1].set_xlabel(
        "PCA1"
    )

    axes[1].set_ylabel(
        "PCA2"
    )

    axes[1].grid(True)

    fig.colorbar(
        scatter,
        ax=axes[1],
        label="Cluster"
    )

    plt.suptitle(
        f"Agglomerative Clustering — {FEATURE_GROUP}",
        fontsize=14
    )

    plt.tight_layout()

    plot_path = (
        RESULTS_DIR /
        f"{FEATURE_GROUP}_agglomerative_plots.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    # ====================================================
    # PRINT
    # ====================================================

    print("\n=== AGGLOMERATIVE CONCLUÍDO ===")

    print(
        f"Grupo: {FEATURE_GROUP}"
    )

    print(
        f"Melhor K: {best_k}"
    )

    print(
        f"Melhor Silhouette: "
        f"{best_row['silhouette']:.4f}"
    )

    print(
        f"Features usadas: "
        f"{len(features)}"
    )

    print(
        f"Tempo: "
        f"{runtime:.2f}s"
    )

    print(
        "\nOutputs guardados em:"
    )

    print(RESULTS_DIR)

    print(
        f"Plot: {plot_path}"
    )


if __name__ == "__main__":
    main()