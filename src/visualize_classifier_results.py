import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
PROBLEM_ORDER = {
    "vertex_cover": 0,
    "independent_set": 1,
    "dominating_set": 2,
    "clique": 3,
}
PROBLEM_TITLES = {
    "vertex_cover": "Vertex Cover",
    "independent_set": "Independent Set",
    "dominating_set": "Dominating Set",
    "clique": "Clique",
}


VISUAL_SUBDIRS = {
    "metric_heatmap": "01_metric_heatmap",
    "time_breakdown": "02_time_breakdown",
    "tradeoff": "03_tradeoff",
    "confusion_matrices": "04_confusion_matrices",
    "feature_projection": "05_feature_projection",
    "summaries": "summaries",
}


def build_paths(artifacts_dir: Path) -> dict[str, Path]:
    output_dir = artifacts_dir / "visuals"
    for subdir in VISUAL_SUBDIRS.values():
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    return {
        "artifacts_dir": artifacts_dir,
        "results_csv": artifacts_dir / "classifier_results.csv",
        "features_csv": artifacts_dir / "fastmap_features.csv",
        "predictions_csv": artifacts_dir / "classifier_predictions.csv",
        "output_dir": output_dir,
    }


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="ascii", newline="") as handle:
        return list(csv.DictReader(handle))


def load_results(results_csv: Path) -> list[dict]:
    rows = load_csv(results_csv)
    numeric_fields = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "embed_time_seconds",
        "train_time_seconds",
        "inference_time_seconds",
        "total_time_seconds",
    }
    for row in rows:
        row["problem"] = row.get("problem", "vertex_cover") or "vertex_cover"
        for field in numeric_fields:
            row[field] = float(row[field])
    return rows


def load_features(features_csv: Path) -> tuple[list[dict], list[str]]:
    rows = load_csv(features_csv)
    for row in rows:
        row["problem"] = row.get("problem", "vertex_cover") or "vertex_cover"
    feature_names = [key for key in rows[0].keys() if key not in {"graph_path", "label", "embedding", "problem"}]
    return rows, feature_names


def load_predictions(predictions_csv: Path) -> list[dict]:
    rows = load_csv(predictions_csv)
    for row in rows:
        row["problem"] = row.get("problem", "vertex_cover") or "vertex_cover"
        try:
            row["score"] = float(row["score"])
        except ValueError:
            row["score"] = np.nan
    return rows


def clear_old_visuals(output_dir: Path) -> None:
    for path in output_dir.rglob("*"):
        if path.is_file():
            path.unlink()


def row_label(row: dict) -> str:
    classifier = row.get("classifier", "")
    return row["embedding"] if not classifier else f"{row['embedding']}\n{classifier}"


def ordered_problems(rows: list[dict]) -> list[str]:
    return sorted(
        {row.get("problem", "vertex_cover") for row in rows},
        key=lambda problem: (PROBLEM_ORDER.get(problem, 999), problem),
    )


def problem_title(problem: str) -> str:
    return PROBLEM_TITLES.get(problem, problem.replace("_", " ").title())


def split_rows_by_problem(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    return [(problem, [row for row in rows if row.get("problem", "vertex_cover") == problem]) for problem in ordered_problems(rows)]


STEM_TO_SUBDIR = {
    "01_embedding_metric_heatmap": VISUAL_SUBDIRS["metric_heatmap"],
    "02_embedding_time_breakdown": VISUAL_SUBDIRS["time_breakdown"],
    "03_embedding_tradeoff": VISUAL_SUBDIRS["tradeoff"],
    "04_embedding_confusion_matrices": VISUAL_SUBDIRS["confusion_matrices"],
    "05_embedding_feature_projection": VISUAL_SUBDIRS["feature_projection"],
}


def figure_output_path(output_dir: Path, stem: str, problem: str, num_problems: int) -> Path:
    subdir = output_dir / STEM_TO_SUBDIR.get(stem, ".")
    filename = f"{stem}.png" if num_problems == 1 else f"{problem}_{stem}.png"
    return subdir / filename


def ordered_rows(rows: list[dict]) -> list[dict]:
    embedding_order = {
        "fastmap_python": 0,
        "fastmap_java": 1,
        "graph2vec": 2,
        "node2vec": 3,
        "deepwalk": 4,
    }
    classifier_order = {
        "random_forest": 0,
        "svm_rbf": 1,
        "logistic_regression": 2,
        "mlp": 3,
    }
    return sorted(
        rows,
        key=lambda row: (
            PROBLEM_ORDER.get(row.get("problem", "vertex_cover"), 999),
            embedding_order.get(row["embedding"], 999),
            classifier_order.get(row.get("classifier", ""), 999),
            row["embedding"],
            row.get("classifier", ""),
        ),
    )


def save_embedding_metric_heatmap(rows: list[dict], output_dir: Path) -> None:
    grouped_rows = split_rows_by_problem(ordered_rows(rows))
    metrics = ["accuracy", "precision", "recall", "f1"]
    colors = {
        "random_forest": "#4e79a7",
        "svm_rbf": "#f28e2b",
        "logistic_regression": "#59a14f",
        "mlp": "#e15759",
    }

    for problem, problem_rows in grouped_rows:
        embeddings = []
        classifiers = []
        for row in problem_rows:
            if row["embedding"] not in embeddings:
                embeddings.append(row["embedding"])
            classifier = row.get("classifier", "")
            if classifier not in classifiers:
                classifiers.append(classifier)

        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True, sharey=True)
        axes = axes.ravel()
        x = np.arange(len(embeddings))
        width = 0.18 if len(classifiers) >= 4 else 0.22

        for ax, metric in zip(axes, metrics):
            for idx, classifier in enumerate(classifiers):
                values = []
                for embedding in embeddings:
                    match = next(
                        row for row in problem_rows
                        if row["embedding"] == embedding and row.get("classifier", "") == classifier
                    )
                    values.append(match[metric])
                offset = (idx - (len(classifiers) - 1) / 2) * width
                bars = ax.bar(
                    x + offset,
                    values,
                    width=width,
                    label=classifier.replace("_", " "),
                    color=colors.get(classifier, "#777777"),
                )
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 0.01,
                        f"{value:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        rotation=90,
                    )
            ax.set_title(metric.upper())
            ax.set_ylim(0.0, 1.02)
            ax.grid(axis="y", alpha=0.3)
            ax.set_xticks(x)
            ax.set_xticklabels(embeddings, rotation=20, ha="right")

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.03),
            ncol=len(classifiers),
            frameon=False,
        )
        fig.suptitle(f"{problem_title(problem)}: metric comparison by embedding and classifier", fontsize=14)
        fig.tight_layout(rect=(0, 0.08, 1, 0.92))
        fig.savefig(figure_output_path(output_dir, "01_embedding_metric_heatmap", problem, len(grouped_rows)), dpi=180)
        plt.close(fig)


def save_embedding_time_standalone(rows: list[dict], output_dir: Path) -> None:
    # Embedding time is method-specific, not problem-specific.
    # Sum embed_time_seconds across all problems per embedding to get the true total.
    embedding_order = ["fastmap_python", "fastmap_java", "graph2vec", "node2vec", "deepwalk"]
    embeddings_present = sorted(
        {row["embedding"] for row in rows},
        key=lambda e: (embedding_order.index(e) if e in embedding_order else 999),
    )
    totals = {}
    for emb in embeddings_present:
        totals[emb] = sum(row["embed_time_seconds"] for row in rows if row["embedding"] == emb)

    colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2"]
    x = np.arange(len(embeddings_present))
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, log_scale in ((ax_lin, False), (ax_log, True)):
        bars = ax.bar(x, [totals[e] for e in embeddings_present], color=colors[:len(embeddings_present)])
        for bar, emb in zip(bars, embeddings_present):
            val = totals[emb]
            label = f"{val:.3f}s" if val < 1 else f"{val:.2f}s"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * (1.05 if log_scale else 1.01),
                    label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(embeddings_present, rotation=15, ha="right")
        ax.set_ylabel("Seconds (log scale)" if log_scale else "Seconds")
        ax.set_title("Log scale" if log_scale else "Linear scale")
        ax.grid(axis="y", alpha=0.3)
        if log_scale:
            ax.set_yscale("log")

    fig.suptitle("Embedding time per method (100 graphs)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / VISUAL_SUBDIRS["time_breakdown"] / "00_embedding_time_standalone.png", dpi=180)
    plt.close(fig)


def save_embedding_time_breakdown(rows: list[dict], output_dir: Path) -> None:
    grouped_rows = split_rows_by_problem(ordered_rows(rows))
    for problem, problem_rows in grouped_rows:
        labels = [row_label(row) for row in problem_rows]
        x = np.arange(len(labels))
        embed = np.array([row["embed_time_seconds"] for row in problem_rows], dtype=float)
        train = np.array([row["train_time_seconds"] for row in problem_rows], dtype=float)
        infer = np.array([row["inference_time_seconds"] for row in problem_rows], dtype=float)

        fig_width = max(8.8, 0.8 * len(labels))
        fig, ax = plt.subplots(figsize=(fig_width, 5.0))
        ax.bar(x, train, label="Train", color="#b15928")
        ax.bar(x, infer, bottom=train, label="Infer", color="#fb9a99")
        totals = train + infer
        for idx, total in enumerate(totals):
            ax.text(idx, total + 0.001, f"{total:.3f}s", ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Seconds")
        ax.set_title(f"{problem_title(problem)}: train and inference time per pipeline")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figure_output_path(output_dir, "02_embedding_time_breakdown", problem, len(grouped_rows)), dpi=180)
        plt.close(fig)


def save_embedding_tradeoff(rows: list[dict], output_dir: Path) -> None:
    grouped_rows = split_rows_by_problem(ordered_rows(rows))
    for problem, problem_rows in grouped_rows:
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        for row in problem_rows:
            x_val = row["train_time_seconds"] + row["inference_time_seconds"]
            ax.scatter(x_val, row["f1"], s=180, alpha=0.9)
            ax.text(x_val + 0.0005, row["f1"] + 0.001, row_label(row), fontsize=9)
        ax.set_xlabel("Train + inference time (seconds)")
        ax.set_ylabel("F1 score")
        ax.set_title(f"{problem_title(problem)}: classifier quality vs cost (excluding embedding)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figure_output_path(output_dir, "03_embedding_tradeoff", problem, len(grouped_rows)), dpi=180)
        plt.close(fig)


def save_embedding_confusion_matrices(predictions: list[dict], output_dir: Path) -> None:
    actual_order = ["No", "Yes"]
    predicted_order = ["No", "Yes"]
    grouped_predictions = split_rows_by_problem(predictions)
    for problem, problem_predictions in grouped_predictions:
        pairs = sorted({(row["embedding"], row.get("classifier", "")) for row in problem_predictions})

        num_plots = len(pairs)
        num_cols = min(4, max(1, num_plots))
        num_rows = int(np.ceil(num_plots / num_cols))
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(4.4 * num_cols, 4.2 * num_rows))
        axes = np.atleast_1d(axes).ravel()

        for ax, (embedding, classifier) in zip(axes, pairs):
            subset = [
                row for row in problem_predictions
                if row["embedding"] == embedding and row.get("classifier", "") == classifier
            ]
            matrix = np.zeros((2, 2), dtype=int)
            for row in subset:
                i = actual_order.index(row["actual_label"])
                j = predicted_order.index(row["predicted_label"])
                matrix[i, j] += 1
            image = ax.imshow(matrix, cmap="Blues")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(predicted_order)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(actual_order)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            title = embedding if not classifier else f"{embedding}\n{classifier}"
            ax.set_title(title)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=11)

        for ax in axes[num_plots:]:
            ax.axis("off")

        fig.colorbar(image, ax=axes.tolist(), shrink=0.85)
        fig.suptitle(f"{problem_title(problem)}: held-out confusion matrices by embedding and classifier", fontsize=13)
        fig.subplots_adjust(top=0.86, wspace=0.35, hspace=0.35)
        fig.savefig(figure_output_path(output_dir, "04_embedding_confusion_matrices", problem, len(grouped_predictions)), dpi=180)
        plt.close(fig)


def save_feature_projection(rows: list[dict], feature_names: list[str], output_dir: Path) -> None:
    colors = {"Yes": "#1f77b4", "No": "#d62728"}
    grouped_rows = split_rows_by_problem(rows)
    for problem, problem_rows in grouped_rows:
        embeddings = sorted({row["embedding"] for row in problem_rows})
        fig, axes = plt.subplots(1, len(embeddings), figsize=(5.2 * len(embeddings), 4.6))
        if len(embeddings) == 1:
            axes = [axes]

        for ax, embedding in zip(axes, embeddings):
            subset = [row for row in problem_rows if row["embedding"] == embedding]
            usable_feature_names = [
                name for name in feature_names
                if all(row.get(name, "") not in {"", None} for row in subset)
            ]
            X = np.array([[float(row[name]) for name in usable_feature_names] for row in subset], dtype=float)
            y = np.array([row["label"] for row in subset])
            projected = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(X))

            for label in sorted(set(y)):
                mask = y == label
                ax.scatter(projected[mask, 0], projected[mask, 1], s=110, color=colors.get(label, "#555555"), label=label)

            for idx, row in enumerate(subset):
                graph_name = Path(row["graph_path"]).stem
                ax.text(projected[idx, 0] + 0.03, projected[idx, 1] + 0.03, f"{graph_name} (k={row['k']})", fontsize=7)

            ax.set_title(embedding)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(alpha=0.3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right")
        fig.suptitle(f"{problem_title(problem)}: graph-vector projection for each graph embedding", fontsize=13)
        fig.tight_layout()
        fig.savefig(figure_output_path(output_dir, "05_embedding_feature_projection", problem, len(grouped_rows)), dpi=180)
        plt.close(fig)


def save_prediction_details(predictions: list[dict], output_dir: Path) -> None:
    lines = ["Held-out test predictions by embedding and classifier", ""]
    for problem, problem_predictions in split_rows_by_problem(predictions):
        lines.append(problem_title(problem))
        lines.append("")
        pairs = sorted({(row["embedding"], row.get("classifier", "")) for row in problem_predictions})
        for embedding, classifier in pairs:
            title = embedding if not classifier else f"{embedding} | {classifier}"
            lines.append(title)
            subset = [
                row for row in problem_predictions
                if row["embedding"] == embedding and row.get("classifier", "") == classifier
            ]
            for row in subset:
                graph_name = Path(row["graph_path"]).stem
                score_text = "nan" if np.isnan(row["score"]) else f"{row['score']:.4f}"
                lines.append(
                    f"{graph_name} (k={row.get('k', '?')}): actual={row['actual_label']}, "
                    f"predicted={row['predicted_label']}, score={score_text}"
                )
            lines.append("")
    (output_dir / VISUAL_SUBDIRS["summaries"] / "prediction_details.txt").write_text("\n".join(lines), encoding="ascii")


def save_summary(rows: list[dict], output_dir: Path) -> None:
    rows = ordered_rows(rows)
    best_f1 = max(rows, key=lambda row: row["f1"])
    fastest = min(rows, key=lambda row: row["total_time_seconds"])
    classifiers = sorted({row.get("classifier", "unknown") for row in rows})
    problems = [problem_title(problem) for problem in ordered_problems(rows)]
    lines = [
        "Embedding and classifier comparison summary",
        "",
        f"Problems included: {', '.join(problems)}",
        f"Classifiers included: {', '.join(classifiers)}",
        (
            f"Best pipeline by F1: {problem_title(best_f1['problem'])} | "
            f"{best_f1['embedding']} + {best_f1.get('classifier', 'unknown')} ({best_f1['f1']:.4f})"
        ),
        (
            f"Fastest pipeline: {problem_title(fastest['problem'])} | "
            f"{fastest['embedding']} + {fastest.get('classifier', 'unknown')} ({fastest['total_time_seconds']:.4f}s)"
        ),
        "",
        "Interpretation:",
        "Each problem gets its own metric heatmap so the tasks are not mixed together.",
        "The confusion matrices show which pipelines miss Yes/No cases within each decision problem.",
        "The projection plot shows whether each embedding produces graph vectors that separate the classes cleanly for that problem.",
        "",
        "Per-pipeline results:",
    ]
    for row in rows:
        lines.append(
            f"{problem_title(row['problem'])} | {row['embedding']} + {row.get('classifier', 'unknown')}: "
            f"accuracy={row['accuracy']:.4f}, precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, f1={row['f1']:.4f}, total_time={row['total_time_seconds']:.4f}s"
        )
    (output_dir / VISUAL_SUBDIRS["summaries"] / "visual_summary.txt").write_text("\n".join(lines), encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment visuals from CSV artifacts.")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "ml_artifacts")
    args = parser.parse_args()

    paths = build_paths(args.artifacts_dir)
    clear_old_visuals(paths["output_dir"])
    result_rows = load_results(paths["results_csv"])
    feature_rows, feature_names = load_features(paths["features_csv"])
    prediction_rows = load_predictions(paths["predictions_csv"])

    save_embedding_metric_heatmap(result_rows, paths["output_dir"])
    save_embedding_time_standalone(result_rows, paths["output_dir"])
    save_embedding_time_breakdown(result_rows, paths["output_dir"])
    save_embedding_tradeoff(result_rows, paths["output_dir"])
    save_embedding_confusion_matrices(prediction_rows, paths["output_dir"])
    save_feature_projection(feature_rows, feature_names, paths["output_dir"])
    save_prediction_details(prediction_rows, paths["output_dir"])
    save_summary(result_rows, paths["output_dir"])
    print(f"Saved visuals to {paths['output_dir']}")


if __name__ == "__main__":
    main()
