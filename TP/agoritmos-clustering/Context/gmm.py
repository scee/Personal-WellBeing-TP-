from pathlib import Path
import time

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

from feature_handler import build_feature_matrix, FEATURE_GROUP


OUTPUT_DIR = Path("outputs")
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_MIN = 2
K_MAX = 10
RANDOM_STATE = 42


def main():
    start_time = time.time()

    df, X, X_scaled, X_pca, meta, features = build_feature_matrix()

    metrics = []

    for k in range(K_MIN, K_MAX + 1):
        model = GaussianMixture(
            n_components=k,
            random_state=RANDOM_STATE,
            covariance_type="full"
        )

        labels = model.fit_predict(X_scaled)

        silhouette = silhouette_score(X_scaled, labels)
        bic = model.bic(X_scaled)
        aic = model.aic(X_scaled)

        metrics.append({
            "k": k,
            "silhouette": silhouette,
            "bic": bic,
            "aic": aic
        })

        print(f"K={k} | Silhouette={silhouette:.4f} | BIC={bic:.2f} | AIC={aic:.2f}")

    metrics_df = pd.DataFrame(metrics)

    best_row = metrics_df.loc[metrics_df["silhouette"].idxmax()]
    best_k = int(best_row["k"])

    final_model = GaussianMixture(
        n_components=best_k,
        random_state=RANDOM_STATE,
        covariance_type="full"
    )

    final_labels = final_model.fit_predict(X_scaled)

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
        "algorithm": "GMM",
        "feature_group": FEATURE_GROUP,
        "best_k": best_k,
        "best_silhouette": float(best_row["silhouette"]),
        "best_bic": float(best_row["bic"]),
        "best_aic": float(best_row["aic"]),
        "n_features": len(features),
        "n_samples": len(X),
        "runtime_seconds": runtime
    }])

    metrics_df.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_gmm_metrics.csv", index=False)
    results.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_gmm_clusters.csv", index=False)
    cluster_counts.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_gmm_cluster_counts.csv", index=False)
    cluster_summary.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_gmm_cluster_summary.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{FEATURE_GROUP}_gmm_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(metrics_df["k"], metrics_df["bic"], marker="o")
    axes[0].set_title("BIC por número de clusters")
    axes[0].set_xlabel("Número de clusters")
    axes[0].set_ylabel("BIC")
    axes[0].grid(True)

    axes[1].plot(metrics_df["k"], metrics_df["silhouette"], marker="o")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Número de clusters")
    axes[1].set_ylabel("Silhueta")
    axes[1].grid(True)

    scatter = axes[2].scatter(
        results["PCA1"],
        results["PCA2"],
        c=results["cluster"],
        s=10,
        alpha=0.7
    )
    axes[2].set_title(f"GMM em PCA 2D (K={best_k})")
    axes[2].set_xlabel("PCA1")
    axes[2].set_ylabel("PCA2")
    axes[2].grid(True)
    fig.colorbar(scatter, ax=axes[2], label="Cluster")

    plt.suptitle(f"GMM — {FEATURE_GROUP}", fontsize=14)
    plt.tight_layout()

    plot_path = RESULTS_DIR / f"{FEATURE_GROUP}_gmm_plots.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("\n=== GMM CONCLUÍDO ===")
    print(f"Grupo: {FEATURE_GROUP}")
    print(f"Melhor K: {best_k}")
    print(f"Melhor Silhouette: {best_row['silhouette']:.4f}")
    print(f"BIC: {best_row['bic']:.2f}")
    print(f"AIC: {best_row['aic']:.2f}")
    print(f"Tempo: {runtime:.2f}s")
    print(f"Outputs: {RESULTS_DIR}")


if __name__ == "__main__":
    main()