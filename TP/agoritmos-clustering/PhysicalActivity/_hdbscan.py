from pathlib import Path
import time

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_score
import hdbscan

from feature_handler import build_feature_matrix, FEATURE_GROUP


OUTPUT_DIR = Path("outputs")
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MIN_CLUSTER_SIZES = [25, 50, 75, 100, 150, 200]
MIN_SAMPLES = None


def safe_silhouette(X_scaled, labels):
    valid_mask = labels != -1

    if valid_mask.sum() < 2:
        return None

    valid_labels = labels[valid_mask]

    if len(set(valid_labels)) < 2:
        return None

    return silhouette_score(X_scaled[valid_mask], valid_labels)


def main():
    start_time = time.time()

    df, X, X_scaled, X_pca, meta, features = build_feature_matrix()

    metrics = []

    for min_cluster_size in MIN_CLUSTER_SIZES:
        model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=MIN_SAMPLES
        )

        labels = model.fit_predict(X_scaled)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_outliers = int((labels == -1).sum())
        outlier_pct = n_outliers / len(labels) * 100

        silhouette = safe_silhouette(X_scaled, labels)

        metrics.append({
            "min_cluster_size": min_cluster_size,
            "n_clusters": n_clusters,
            "n_outliers": n_outliers,
            "outlier_pct": outlier_pct,
            "silhouette": silhouette
        })

        print(
            f"min_cluster_size={min_cluster_size} | "
            f"clusters={n_clusters} | "
            f"outliers={n_outliers} | "
            f"silhouette={silhouette}"
        )

    metrics_df = pd.DataFrame(metrics)

    valid_metrics = metrics_df.dropna(subset=["silhouette"])

    if valid_metrics.empty:
        best_row = metrics_df.iloc[0]
    else:
        best_row = valid_metrics.loc[valid_metrics["silhouette"].idxmax()]

    best_min_cluster_size = int(best_row["min_cluster_size"])

    final_model = hdbscan.HDBSCAN(
        min_cluster_size=best_min_cluster_size,
        min_samples=MIN_SAMPLES
    )

    final_labels = final_model.fit_predict(X_scaled)

    n_clusters = len(set(final_labels)) - (1 if -1 in final_labels else 0)
    n_outliers = int((final_labels == -1).sum())

    final_silhouette = safe_silhouette(X_scaled, final_labels)

    results = meta.copy()
    results["cluster"] = final_labels
    results["PCA1"] = X_pca[:, 0]
    results["PCA2"] = X_pca[:, 1]

    cluster_counts = results["cluster"].value_counts().sort_index().reset_index()
    cluster_counts.columns = ["cluster", "n_registos"]

    X_with_cluster = X.copy()
    X_with_cluster["cluster"] = final_labels

    cluster_summary = X_with_cluster.groupby("cluster").mean(numeric_only=True).reset_index()

    runtime = time.time() - start_time

    summary = pd.DataFrame([{
        "algorithm": "HDBSCAN",
        "feature_group": FEATURE_GROUP,
        "best_min_cluster_size": best_min_cluster_size,
        "n_clusters": n_clusters,
        "n_outliers": n_outliers,
        "outlier_pct": n_outliers / len(final_labels) * 100,
        "silhouette": final_silhouette,
        "n_features": len(features),
        "n_samples": len(X),
        "runtime_seconds": runtime
    }])

    metrics_df.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_metrics.csv", index=False)
    results.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_clusters.csv", index=False)
    cluster_counts.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_cluster_counts.csv", index=False)
    cluster_summary.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_cluster_summary.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(metrics_df["min_cluster_size"], metrics_df["n_clusters"], marker="o")
    axes[0].set_title("Nº de clusters")
    axes[0].set_xlabel("min_cluster_size")
    axes[0].set_ylabel("Clusters")
    axes[0].grid(True)

    axes[1].plot(metrics_df["min_cluster_size"], metrics_df["outlier_pct"], marker="o")
    axes[1].set_title("Percentagem de outliers")
    axes[1].set_xlabel("min_cluster_size")
    axes[1].set_ylabel("Outliers (%)")
    axes[1].grid(True)

    scatter = axes[2].scatter(
        results["PCA1"],
        results["PCA2"],
        c=results["cluster"],
        s=10,
        alpha=0.7
    )
    axes[2].set_title(f"HDBSCAN em PCA 2D ({n_clusters} clusters)")
    axes[2].set_xlabel("PCA1")
    axes[2].set_ylabel("PCA2")
    axes[2].grid(True)
    fig.colorbar(scatter, ax=axes[2], label="Cluster")

    plt.suptitle(f"HDBSCAN — {FEATURE_GROUP}", fontsize=14)
    plt.tight_layout()

    plot_path = RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_plots.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("\n=== HDBSCAN CONCLUÍDO ===")
    print(f"Grupo: {FEATURE_GROUP}")
    print(f"Melhor min_cluster_size: {best_min_cluster_size}")
    print(f"Clusters: {n_clusters}")
    print(f"Outliers: {n_outliers}")
    print(f"Silhouette: {final_silhouette}")
    print(f"Tempo: {runtime:.2f}s")
    print(f"Outputs: {RESULTS_DIR}")


if __name__ == "__main__":
    main()