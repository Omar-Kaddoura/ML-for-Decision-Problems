import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


def load_features(features_csv: Path) -> list[dict]:
    rows = load_csv(features_csv)
    for row in rows:
        row["problem"] = row.get("problem", "vertex_cover") or "vertex_cover"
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
}


def figure_output_path(output_dir: Path, stem: str, problem: str, num_problems: int) -> Path:
    subdir = output_dir / STEM_TO_SUBDIR.get(stem, ".")
    filename = f"{stem}.png" if num_problems == 1 else f"{problem}_{stem}.png"
    return subdir / filename


def ordered_rows(rows: list[dict]) -> list[dict]:
    embedding_order = {
        "fastmap_only": 0,
        "node2vec_pure": 1,
        "deepwalk_pure": 2,
        "graph2vec_pure": 3,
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
    metric = "accuracy"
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

        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        x = np.arange(len(embeddings))
        width = 0.18 if len(classifiers) >= 4 else 0.22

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
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=len(classifiers), frameon=False)

        fig.suptitle(f"{problem_title(problem)}: accuracy by embedding and classifier", fontsize=14)
        fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        fig.savefig(figure_output_path(output_dir, "01_embedding_metric_heatmap", problem, len(grouped_rows)), dpi=180)
        plt.close(fig)


def save_embedding_time_standalone(rows: list[dict], output_dir: Path, num_graphs: int) -> None:
    # Embedding time is method-specific, not problem-specific.
    # Sum embed_time_seconds across all problems per embedding to get the true total.
    embedding_order = ["fastmap_only", "node2vec_pure", "deepwalk_pure", "graph2vec_pure"]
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

    fig.suptitle(f"Embedding time per method ({num_graphs} graphs)", fontsize=13)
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


def save_summary(rows: list[dict], output_dir: Path) -> None:
    rows = ordered_rows(rows)
    best_accuracy = max(rows, key=lambda row: row["accuracy"])
    fastest = min(rows, key=lambda row: row["total_time_seconds"])
    classifiers = sorted({row.get("classifier", "unknown") for row in rows})
    problems = [problem_title(problem) for problem in ordered_problems(rows)]
    lines = [
        "Embedding and classifier comparison summary",
        "",
        f"Problems included: {', '.join(problems)}",
        f"Classifiers included: {', '.join(classifiers)}",
        (
            f"Best pipeline by accuracy: {problem_title(best_accuracy['problem'])} | "
            f"{best_accuracy['embedding']} + {best_accuracy.get('classifier', 'unknown')} ({best_accuracy['accuracy']:.4f})"
        ),
        (
            f"Fastest pipeline: {problem_title(fastest['problem'])} | "
            f"{fastest['embedding']} + {fastest.get('classifier', 'unknown')} ({fastest['total_time_seconds']:.4f}s)"
        ),
        "",
        "Per-pipeline results:",
    ]
    for row in rows:
        lines.append(
            f"{problem_title(row['problem'])} | {row['embedding']} + {row.get('classifier', 'unknown')}: "
            f"accuracy={row['accuracy']:.4f}, total_time={row['total_time_seconds']:.4f}s"
        )
    (output_dir / VISUAL_SUBDIRS["summaries"] / "visual_summary.txt").write_text("\n".join(lines), encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment visuals from CSV artifacts.")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "ml_artifacts")
    args = parser.parse_args()

    paths = build_paths(args.artifacts_dir)
    clear_old_visuals(paths["output_dir"])
    result_rows = load_results(paths["results_csv"])
    feature_rows = load_features(paths["features_csv"])

    num_graphs = len({row["graph_path"] for row in feature_rows})

    save_embedding_metric_heatmap(result_rows, paths["output_dir"])
    save_embedding_time_standalone(result_rows, paths["output_dir"], num_graphs)
    save_embedding_time_breakdown(result_rows, paths["output_dir"])
    save_summary(result_rows, paths["output_dir"])
    print(f"Saved visuals to {paths['output_dir']}")


if __name__ == "__main__":
    main()
