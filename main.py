
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

from sklearn.cluster import (
    AgglomerativeClustering,
    DBSCAN,
    KMeans,
    MiniBatchKMeans,
)
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42

DATA_PATH = Path("data/processed/casas_windows.csv")
RESULTS_DIR = Path("results")

HOUSE_DEFAULT = "aruba"

DBSCAN_EPS = 0.10
DBSCAN_MIN_SAMPLES = 8

BATCH_SIZE = 2048

DRIFT_STD_MULTIPLIER = 3.0


def load_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {data_path}\n"
            "Проверь расположение файла casas_windows.csv.gz."
        )

    print("\nЗагрузка датасета...")

    df = pd.read_csv(data_path)

    required_columns = {"house", "window_start", "activity"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"В датасете отсутствуют обязательные столбцы: {missing}"
        )

    feature_columns = [
        column
        for column in df.columns
        if column.endswith("_active")
    ]

    if not feature_columns:
        raise ValueError(
            "Не найдены бинарные признаки датчиков с окончанием _active."
        )

    df["window_start"] = pd.to_datetime(
        df["window_start"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["window_start", "activity", "house"]
    ).copy()

    df["activity"] = df["activity"].astype(str)

    df[feature_columns] = (
        df[feature_columns]
        .fillna(0)
        .astype(np.uint8)
    )

    print(f"Количество записей: {len(df):,}")
    print(f"Количество признаков: {len(feature_columns)}")
    print(f"Количество домов: {df['house'].nunique()}")

    return df


def select_house(
    df: pd.DataFrame,
    house: str
) -> pd.DataFrame:
    available_houses = sorted(
        df["house"].astype(str).unique()
    )

    if house not in available_houses:
        raise ValueError(
            f"Дом '{house}' отсутствует в датасете.\n"
            f"Доступные дома: {available_houses}"
        )

    result = df[
        df["house"].astype(str) == house
    ].copy()

    result = result.sort_values(
        "window_start"
    ).reset_index(drop=True)

    print(f"\nВыбран дом: {house}")
    print(f"Количество окон: {len(result):,}")

    return result


def prepare_features(
    df: pd.DataFrame
):
    feature_columns = [
        column
        for column in df.columns
        if column.endswith("_active")
    ]

    X = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    y = df["activity"].astype(str).to_numpy()

    labeled_mask = y != "Unlabeled"

    labeled_activities = sorted(
        np.unique(y[labeled_mask])
    )

    print("\nРаспознанные виды активности:")

    for activity in labeled_activities:
        count = int(np.sum(y == activity))
        print(f"  {activity}: {count:,}")

    print(
        f"\nКоличество известных классов: "
        f"{len(labeled_activities)}"
    )

    return X, y, feature_columns, labeled_mask, labeled_activities


def get_cluster_count(
    y: np.ndarray,
    requested_clusters: int = 0
) -> int:
    known = y[y != "Unlabeled"]

    if len(known) == 0:
        raise ValueError(
            "В выбранном доме нет размеченных активностей."
        )

    if requested_clusters > 0:
        return requested_clusters

    return len(np.unique(known))


def mapped_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    if len(y_true) == 0:
        return float("nan")

    true_labels, true_encoded = np.unique(
        y_true,
        return_inverse=True
    )

    pred_labels, pred_encoded = np.unique(
        y_pred,
        return_inverse=True
    )

    matrix = confusion_matrix(
        true_encoded,
        pred_encoded,
        labels=np.arange(
            max(len(true_labels), len(pred_labels))
        )
    )

    row_ind, col_ind = linear_sum_assignment(
        -matrix
    )

    correct = matrix[row_ind, col_ind].sum()

    return float(correct / len(y_true))


def evaluate_clustering(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method_name: str
) -> dict:
    result = {
        "method": method_name,
        "ARI": np.nan,
        "NMI": np.nan,
        "Accuracy": np.nan,
        "Noise_share": np.nan,
        "Samples": int(len(y_true)),
    }

    if len(y_true) == 0:
        return result

    result["ARI"] = float(
        adjusted_rand_score(y_true, y_pred)
    )

    result["NMI"] = float(
        normalized_mutual_info_score(y_true, y_pred)
    )

    non_noise = y_pred != -1

    if np.any(non_noise):
        result["Accuracy"] = mapped_accuracy(
            y_true[non_noise],
            y_pred[non_noise]
        )

    result["Noise_share"] = float(
        np.mean(y_pred == -1)
    )

    return result


def run_baseline_models(
    X: np.ndarray,
    y: np.ndarray,
    n_clusters: int,
    sample_size: int,
    dbscan_size: int,
    agglo_size: int,
    seed: int
):
    rng = np.random.default_rng(seed)

    n_samples = len(X)

    print("\nK-Means")

    if sample_size > 0 and n_samples > sample_size:
        indices = rng.choice(
            n_samples,
            size=sample_size,
            replace=False
        )
    else:
        indices = np.arange(n_samples)

    X_kmeans = X[indices]
    y_kmeans = y[indices]

    scaler_kmeans = StandardScaler()

    X_kmeans_scaled = scaler_kmeans.fit_transform(
        X_kmeans
    )

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=10
    )

    kmeans_labels = kmeans.fit_predict(
        X_kmeans_scaled
    )

    kmeans_metrics = evaluate_clustering(
        y_kmeans[y_kmeans != "Unlabeled"],
        kmeans_labels[y_kmeans != "Unlabeled"],
        "K-Means"
    )

    print("K-Means завершён.")

    print("\nDBSCAN")

    if dbscan_size > 0 and n_samples > dbscan_size:
        db_indices = rng.choice(
            n_samples,
            size=dbscan_size,
            replace=False
        )
    else:
        db_indices = np.arange(n_samples)

    X_dbscan = X[db_indices]
    y_dbscan = y[db_indices]

    dbscan = DBSCAN(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES,
        metric="hamming"
    )

    dbscan_labels = dbscan.fit_predict(
        X_dbscan
    )

    dbscan_mask = y_dbscan != "Unlabeled"

    dbscan_metrics = evaluate_clustering(
        y_dbscan[dbscan_mask],
        dbscan_labels[dbscan_mask],
        "DBSCAN"
    )

    dbscan_metrics["Noise_share"] = float(
        np.mean(dbscan_labels == -1)
    )

    print(
        "Количество кластеров DBSCAN:",
        len(set(dbscan_labels) - {-1})
    )

    print(
        "Доля шумовых точек:",
        f"{np.mean(dbscan_labels == -1):.2%}"
    )

    print("\nAgglomerative Clustering")

    if agglo_size > 0 and n_samples > agglo_size:
        agglo_indices = rng.choice(
            n_samples,
            size=agglo_size,
            replace=False
        )
    else:
        agglo_indices = np.arange(n_samples)

    X_agglo = X[agglo_indices]
    y_agglo = y[agglo_indices]

    scaler_agglo = StandardScaler()

    X_agglo_scaled = scaler_agglo.fit_transform(
        X_agglo
    )

    agglo = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    agglo_labels = agglo.fit_predict(
        X_agglo_scaled
    )

    agglo_mask = y_agglo != "Unlabeled"

    agglo_metrics = evaluate_clustering(
        y_agglo[agglo_mask],
        agglo_labels[agglo_mask],
        "Agglomerative"
    )

    print("Агломеративная кластеризация завершена.")

    metrics = [
        kmeans_metrics,
        dbscan_metrics,
        agglo_metrics
    ]

    kmeans_predictions = pd.DataFrame({
        "true_activity": y_kmeans,
        "cluster": kmeans_labels
    })

    return (
        metrics,
        kmeans_predictions,
        X_kmeans_scaled,
        kmeans_labels
    )


def run_adaptive_clustering(
    X: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    n_clusters: int,
    batch_size: int,
    seed: int
):
    print("\nAdaptive Mini-Batch K-Means")

    if len(X) < n_clusters:
        raise ValueError(
            "Количество объектов меньше количества кластеров."
        )

    if batch_size < n_clusters:
        raise ValueError(
            "Размер пакета должен быть не меньше числа кластеров."
        )

    initial_size = max(
        batch_size,
        min(len(X) // 10, batch_size * 5)
    )

    initial_size = min(
        initial_size,
        len(X)
    )

    scaler = StandardScaler()

    scaler.fit(X[:initial_size])

    X_scaled = scaler.transform(X)

    initial_data = X_scaled[:initial_size]

    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=batch_size,
        n_init=10,
        reassignment_ratio=0.01
    )

    model.fit(initial_data)

    initial_distances = model.transform(
        initial_data
    ).min(axis=1)

    baseline_mean = float(
        np.mean(initial_distances)
    )

    baseline_std = float(
        np.std(initial_distances)
    )

    threshold = (
        baseline_mean
        + DRIFT_STD_MULTIPLIER * baseline_std
    )

    print(
        f"Начальный средний уровень расстояния: "
        f"{baseline_mean:.5f}"
    )

    print(
        f"Порог обнаружения изменения: "
        f"{threshold:.5f}"
    )

    predictions = np.full(
        len(X),
        -1,
        dtype=int
    )

    predictions[:initial_size] = model.predict(
        initial_data
    )

    drift_events = []

    for start in range(initial_size, len(X), batch_size):

        end = min(
            start + batch_size,
            len(X)
        )

        batch = X_scaled[start:end]

        distances = model.transform(
            batch
        ).min(axis=1)

        batch_mean_distance = float(
            np.mean(distances)
        )

        drift_detected = (
            batch_mean_distance > threshold
        )

        if drift_detected:

            print(
                f"Обнаружено изменение в пакете "
                f"{start}:{end}"
            )

            drift_events.append({
                "start_index": int(start),
                "end_index": int(end),
                "timestamp": str(timestamps[start]),
                "mean_distance": batch_mean_distance,
                "threshold": float(threshold)
            })

            if len(batch) >= n_clusters:

                model = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    random_state=seed + start,
                    batch_size=batch_size,
                    n_init=10
                )

                model.fit(batch)

        else:
            model.partial_fit(batch)

        predictions[start:end] = model.predict(
            batch
        )

    known_mask = y != "Unlabeled"

    adaptive_metrics = evaluate_clustering(
        y[known_mask],
        predictions[known_mask],
        "Adaptive MiniBatchKMeans"
    )

    print("\nАдаптивная кластеризация завершена.")

    print(
        f"Количество обнаруженных изменений: "
        f"{len(drift_events)}"
    )

    return (
        predictions,
        drift_events,
        adaptive_metrics
    )


def plot_activity_distribution(
    df: pd.DataFrame,
    output_path: Path
):
    counts = (
        df["activity"]
        .value_counts()
        .drop(index="Unlabeled", errors="ignore")
        .sort_values(ascending=True)
    )

    plt.figure(figsize=(11, 7))

    counts.plot(
        kind="barh"
    )

    plt.title(
        "Распределение повседневных активностей"
    )

    plt.xlabel(
        "Количество временных окон"
    )

    plt.ylabel(
        "Вид активности"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()


def plot_metrics(
    metrics_df: pd.DataFrame,
    output_path: Path
):
    columns = [
        "ARI",
        "NMI",
        "Accuracy"
    ]

    plot_df = metrics_df.set_index(
        "method"
    )[columns]

    ax = plot_df.plot(
        kind="bar",
        figsize=(11, 6),
        ylim=(0, 1)
    )

    ax.set_title(
        "Сравнение алгоритмов кластеризации"
    )

    ax.set_ylabel(
        "Значение метрики"
    )

    ax.set_xlabel(
        "Алгоритм"
    )

    ax.legend(
        title="Метрика"
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()


def plot_pca(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    output_path: Path
):
    if len(X_scaled) < 2:
        return

    pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE
    )

    transformed = pca.fit_transform(
        X_scaled
    )

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        transformed[:, 0],
        transformed[:, 1],
        c=labels,
        cmap="tab20",
        s=8,
        alpha=0.6
    )

    plt.colorbar(
        scatter,
        label="Номер кластера"
    )

    plt.title(
        "Визуализация кластеров K-Means методом PCA"
    )

    plt.xlabel("Главная компонента 1")
    plt.ylabel("Главная компонента 2")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()


def save_results(
    metrics: list,
    kmeans_predictions: pd.DataFrame,
    adaptive_predictions: np.ndarray,
    drift_events: list,
    timestamps: np.ndarray,
    y: np.ndarray,
    results_dir: Path,
    run_info: dict
):
    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_df = pd.DataFrame(
        metrics
    )

    metrics_path = results_dir / "metrics.csv"

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    kmeans_predictions.to_csv(
        results_dir / "sample_predictions.csv",
        index=False
    )

    adaptive_df = pd.DataFrame({
        "timestamp": timestamps,
        "true_activity": y,
        "cluster": adaptive_predictions
    })

    adaptive_df.to_csv(
        results_dir / "adaptive_predictions.csv",
        index=False
    )

    drift_df = pd.DataFrame(
        drift_events,
        columns=[
            "start_index",
            "end_index",
            "timestamp",
            "mean_distance",
            "threshold"
        ]
    )

    drift_df.to_csv(
        results_dir / "drift_events.csv",
        index=False
    )

    with open(
        results_dir / "run_info.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            run_info,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nРезультаты сохранены:")
    print(f"  {metrics_path}")
    print(f"  {results_dir / 'sample_predictions.csv'}")
    print(f"  {results_dir / 'adaptive_predictions.csv'}")
    print(f"  {results_dir / 'drift_events.csv'}")
    print(f"  {results_dir / 'run_info.json'}")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Сравнение алгоритмов кластеризации "
            "для распознавания ADL по бинарным сенсорам."
        )
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DATA_PATH),
        help="Путь к подготовленному CSV-файлу."
    )

    parser.add_argument(
        "--house",
        type=str,
        default=HOUSE_DEFAULT,
        help="Название дома: aruba, cairo, milan, tulum1 или tulum2."
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=10000,
        help="Размер выборки для K-Means."
    )

    parser.add_argument(
        "--dbscan-size",
        type=int,
        default=2500,
        help="Размер выборки для DBSCAN."
    )

    parser.add_argument(
        "--agglo-size",
        type=int,
        default=2000,
        help="Размер выборки для агломеративной кластеризации."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Размер пакета адаптивного алгоритма."
    )

    parser.add_argument(
        "--clusters",
        type=int,
        default=0,
        help="Количество кластеров. 0 означает автоматический выбор."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Начальное значение генератора случайных чисел."
    )

    args = parser.parse_args()

    df = load_data(
        Path(args.data)
    )

    df = select_house(
        df,
        args.house
    )

    X, y, feature_columns, labeled_mask, activities = (
        prepare_features(df)
    )

    timestamps = df["window_start"].astype(str).to_numpy()

    n_clusters = get_cluster_count(
        y,
        args.clusters
    )

    print(
        f"\nКоличество кластеров для алгоритмов: "
        f"{n_clusters}"
    )

    (
        baseline_metrics,
        kmeans_predictions,
        X_kmeans_scaled,
        kmeans_labels
    ) = run_baseline_models(
        X=X,
        y=y,
        n_clusters=n_clusters,
        sample_size=args.sample_size,
        dbscan_size=args.dbscan_size,
        agglo_size=args.agglo_size,
        seed=args.seed
    )

    (
        adaptive_predictions,
        drift_events,
        adaptive_metrics
    ) = run_adaptive_clustering(
        X=X,
        y=y,
        timestamps=timestamps,
        n_clusters=n_clusters,
        batch_size=args.batch_size,
        seed=args.seed
    )
    all_metrics = (
        baseline_metrics
        + [adaptive_metrics]
    )
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    run_info = {
        "house": args.house,
        "number_of_windows": int(len(df)),
        "number_of_features": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "activities": activities,
        "number_of_clusters": int(n_clusters),
        "batch_size": int(args.batch_size),
        "dbscan_eps": DBSCAN_EPS,
        "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
        "drift_std_multiplier": DRIFT_STD_MULTIPLIER,
        "random_state": int(args.seed),
        "number_of_drift_events": len(drift_events)
    }

    save_results(
        metrics=all_metrics,
        kmeans_predictions=kmeans_predictions,
        adaptive_predictions=adaptive_predictions,
        drift_events=drift_events,
        timestamps=timestamps,
        y=y,
        results_dir=RESULTS_DIR,
        run_info=run_info
    )

    metrics_df = pd.DataFrame(
        all_metrics
    )

    plot_metrics(
        metrics_df,
        RESULTS_DIR / "metrics_comparison.png"
    )
    plot_activity_distribution(
        df,
        RESULTS_DIR / "activity_distribution.png"
    )
    plot_pca(
        X_kmeans_scaled,
        kmeans_labels,
        RESULTS_DIR / "kmeans_pca.png"
    )
    print("\nИтоговое сравнение алгоритмов")
    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )
    print(
        f"Результаты в: "
        f"{RESULTS_DIR.resolve()}"
    )
if __name__ == "__main__":
    main()
