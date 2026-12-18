from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.clustering import (
    evaluate_kmeans_range,
    fit_kmeans_and_pca,
    get_optimal_k,
    scale_features,
)
from src.data_loader import load_dataset
from src.evaluator import (
    build_comparison_table,
    evaluate_model,
    plot_confusion_matrices,
    plot_model_comparison,
)
from src.models import (
    evaluate_hyperparameters,
    get_best_params,
    train_logistic_regression,
    train_random_forest,
)
from src.preprocessor import (
    encode_categorical,
    handle_missing_values,
    split_and_scale,
)


def plot_hyperparameters(
    results_df: pd.DataFrame,
    save_path: str = "reports/figures/hyperparameters.png",
) -> None:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rf_df = results_df[results_df["model"] == "Random Forest"]
    lr_df = results_df[results_df["model"] == "Logistic Regression"]

    min_score = float(results_df[["mean_accuracy", "mean_f1"]].min().min())
    max_score = float(results_df[["mean_accuracy", "mean_f1"]].max().max())
    y_limits = (max(0.0, min_score - 0.02), min(1.005, max_score + 0.015))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    rf_x = rf_df["value"].astype(int).tolist()
    axes[0].plot(rf_x, rf_df["mean_accuracy"], marker="o", label="Accuracy")
    axes[0].plot(rf_x, rf_df["mean_f1"], marker="s", label="F1-score")
    axes[0].set_title("Random Forest: n_estimators")
    axes[0].set_xlabel("n_estimators")
    axes[0].set_ylabel("Mean CV score")
    axes[0].set_xticks(rf_x)
    axes[0].set_ylim(y_limits)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    lr_x = lr_df["value"].astype(float).tolist()
    axes[1].plot(
        range(len(lr_x)),
        lr_df["mean_accuracy"],
        marker="o",
        label="Accuracy",
    )
    axes[1].plot(
        range(len(lr_x)),
        lr_df["mean_f1"],
        marker="s",
        label="F1-score",
    )
    axes[1].set_title("Logistic Regression: C")
    axes[1].set_xlabel("C")
    axes[1].set_ylabel("Mean CV score")
    axes[1].set_xticks(range(len(lr_x)))
    axes[1].set_xticklabels([str(val) for val in lr_x])
    axes[1].set_ylim(y_limits)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_selection(
    metrics_df: pd.DataFrame,
    optimal_k: int,
    save_path: str = "reports/figures/kmeans_selection.png",
) -> None:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    k_values = metrics_df["k"].astype(int).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(
        k_values,
        metrics_df["inertia"],
        marker="o",
        color="tab:blue",
    )
    axes[0].axvline(
        optimal_k,
        color="tab:red",
        linestyle="--",
        alpha=0.7,
        label=f"k = {optimal_k}",
    )
    axes[0].set_title("Метод ліктя (K-means)")
    axes[0].set_xlabel("Кількість кластерів (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_xticks(k_values)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(
        k_values,
        metrics_df["silhouette_score"],
        marker="s",
        color="tab:green",
    )
    axes[1].axvline(
        optimal_k,
        color="tab:red",
        linestyle="--",
        alpha=0.7,
        label=f"k = {optimal_k}",
    )
    axes[1].set_title("Silhouette Score (K-means)")
    axes[1].set_xlabel("Кількість кластерів (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_values)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca_clusters(
    coords: np.ndarray,
    labels: np.ndarray,
    centers_pca: np.ndarray,
    y_true: pd.Series,
    var_ratio: np.ndarray,
    optimal_k: int,
    save_path: str = "reports/figures/kmeans_pca.png",
) -> None:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    x_label = f"PC1 ({var_ratio[0] * 100:.2f}%)"
    y_label = f"PC2 ({var_ratio[1] * 100:.2f}%)"

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    for cluster_id in sorted(np.unique(labels)):
        mask = labels == cluster_id
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            alpha=0.7,
            s=30,
            label=f"Кластер {cluster_id}",
        )
    axes[0].scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="black",
        marker="X",
        s=140,
        label="Центроїди",
    )
    axes[0].set_title(f"Кластери K-means (k = {optimal_k})")
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(y_label)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    class_names = {0: "Malignant (0)", 1: "Benign (1)"}
    class_colors = {0: "tab:red", 1: "tab:blue"}
    y_array = y_true.to_numpy()
    for class_id in [0, 1]:
        mask = y_array == class_id
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            alpha=0.7,
            s=30,
            color=class_colors[class_id],
            label=class_names[class_id],
        )
    axes[1].set_title("Справжні класи (Breast Cancer)")
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel(y_label)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_best_model(
    metrics_df: pd.DataFrame,
    models: Dict[str, object],
) -> Tuple[str, object]:
    best_row = metrics_df.sort_values(
        by=["f1", "recall_malignant", "accuracy"],
        ascending=[False, False, False],
    ).iloc[0]
    best_name = str(best_row["model"])
    return best_name, models[best_name]


def main() -> None:
    df = load_dataset("data/dataset.csv")
    df_clean = handle_missing_values(df)
    df_encoded = encode_categorical(df_clean)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df_encoded)

    cv_results = evaluate_hyperparameters(X_train, y_train)
    best_n_estimators, best_c = get_best_params(cv_results)
    plot_hyperparameters(cv_results)

    rf_model = train_random_forest(
        X_train,
        y_train,
        n_estimators=best_n_estimators,
    )
    lr_model = train_logistic_regression(
        X_train,
        y_train,
        C=best_c,
    )

    rf_label = f"Random Forest (n_estimators={best_n_estimators})"
    lr_label = f"Logistic Regression (C={best_c})"
    models = {
        rf_label: rf_model,
        lr_label: lr_model,
    }

    models_metrics = {
        name: evaluate_model(model, X_test, y_test)
        for name, model in models.items()
    }
    metrics_df = build_comparison_table(models_metrics)
    plot_confusion_matrices(models, X_test, y_test)
    plot_model_comparison(metrics_df)

    best_name, best_model = select_best_model(metrics_df, models)
    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("model", best_model),
        ]
    )
    model_path = Path("models/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    X_scaled, y_all, _ = scale_features(df_encoded)
    cluster_metrics = evaluate_kmeans_range(X_scaled, k_min=2, k_max=10)
    optimal_k = get_optimal_k(cluster_metrics)
    labels, coords, centers_pca, var_ratio = fit_kmeans_and_pca(
        X_scaled,
        n_clusters=optimal_k,
    )
    plot_kmeans_selection(cluster_metrics, optimal_k)
    plot_pca_clusters(
        coords,
        labels,
        centers_pca,
        y_all,
        var_ratio,
        optimal_k,
    )

    print("Найкращі гіперпараметри (CV):")
    print(f"Random Forest n_estimators={best_n_estimators}")
    print(f"Logistic Regression C={best_c}")
    print("\nМетрики на тестовій вибірці:")
    print(metrics_df.round(4).to_string(index=False))
    print(f"\nОбрана модель: {best_name}")
    print(f"Збережено у: {model_path} ({model_path.stat().st_size} байт)")
    print(f"\nКластеризація K-means: оптимальне k={optimal_k}")
    print(f"Пояснена дисперсія PCA: {var_ratio.sum() * 100:.2f}%")


if __name__ == "__main__":
    main()
