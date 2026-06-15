from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from feature_handler import FEATURE_GROUP


OUTPUT_DIR = Path("outputs")
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def read_summary(path):
    if not path.exists():
        print(f"[AVISO] Não encontrei: {path}")
        return None

    return pd.read_csv(path)


def main():

    files = {
        "KMeans": RESULTS_DIR / f"{FEATURE_GROUP}_kmeans_summary.csv",
        "GMM": RESULTS_DIR / f"{FEATURE_GROUP}_gmm_summary.csv",
        "HDBSCAN": RESULTS_DIR / f"{FEATURE_GROUP}_hdbscan_summary.csv",
        "Agglomerative": RESULTS_DIR / f"{FEATURE_GROUP}_agglomerative_summary.csv",
    }

    summaries = []

    for algorithm, path in files.items():

        df = read_summary(path)

        if df is None:
            continue

        df["algorithm"] = algorithm
        summaries.append(df)

    if not summaries:
        raise RuntimeError(
            "Nenhum ficheiro summary encontrado."
        )

    comparison = pd.concat(
        summaries,
        ignore_index=True
    )

    normalized_rows = []

    for _, row in comparison.iterrows():

        algorithm = row["algorithm"]

        if algorithm == "KMeans":

            n_clusters = row.get("best_k", None)
            silhouette = row.get("best_silhouette", None)
            main_param = f"K={n_clusters}"

        elif algorithm == "GMM":

            n_clusters = row.get("best_k", None)
            silhouette = row.get("best_silhouette", None)
            main_param = f"K={n_clusters}"

        elif algorithm == "HDBSCAN":

            n_clusters = row.get("n_clusters", None)
            silhouette = row.get("silhouette", None)

            main_param = (
                f"min_cluster_size="
                f"{row.get('best_min_cluster_size', None)}"
            )

        elif algorithm == "Agglomerative":

            n_clusters = row.get("best_k", None)
            silhouette = row.get("best_silhouette", None)
            main_param = f"K={n_clusters}"

        else:

            n_clusters = None
            silhouette = None
            main_param = "-"

        normalized_rows.append({
            "algorithm": algorithm,
            "feature_group": FEATURE_GROUP,
            "main_parameter": main_param,
            "n_clusters": n_clusters,
            "silhouette": silhouette,
            "n_features": row.get("n_features", None),
            "n_samples": row.get("n_samples", None),
            "runtime_seconds": row.get(
                "runtime_seconds",
                None
            )
        })

    comparison_final = pd.DataFrame(
        normalized_rows
    )

    comparison_csv = (
        RESULTS_DIR /
        f"{FEATURE_GROUP}_algorithm_comparison.csv"
    )

    comparison_final.to_csv(
        comparison_csv,
        index=False
    )

    # ==========================================
    # PLOTS
    # ==========================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    # Silhouette

    axes[0].bar(
        comparison_final["algorithm"],
        comparison_final["silhouette"]
    )

    axes[0].set_title(
        "Silhouette Score"
    )

    axes[0].set_ylabel(
        "Silhouette"
    )

    axes[0].tick_params(
        axis="x",
        rotation=20
    )

    axes[0].grid(
        True,
        axis="y"
    )

    # Nº clusters

    axes[1].bar(
        comparison_final["algorithm"],
        comparison_final["n_clusters"]
    )

    axes[1].set_title(
        "Número de Clusters"
    )

    axes[1].set_ylabel(
        "Clusters"
    )

    axes[1].tick_params(
        axis="x",
        rotation=20
    )

    axes[1].grid(
        True,
        axis="y"
    )

    # Runtime

    axes[2].bar(
        comparison_final["algorithm"],
        comparison_final["runtime_seconds"]
    )

    axes[2].set_title(
        "Tempo de Execução"
    )

    axes[2].set_ylabel(
        "Segundos"
    )

    axes[2].tick_params(
        axis="x",
        rotation=20
    )

    axes[2].grid(
        True,
        axis="y"
    )

    plt.suptitle(
        f"Comparação dos Algoritmos - "
        f"{FEATURE_GROUP}",
        fontsize=14
    )

    plt.tight_layout()

    plot_path = (
        RESULTS_DIR /
        f"{FEATURE_GROUP}_algorithm_comparison.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    print("\n=== COMPARAÇÃO CONCLUÍDA ===")

    print(comparison_final)

    print("\nCSV:")
    print(comparison_csv)

    print("\nPlot:")
    print(plot_path)


if __name__ == "__main__":
    main()