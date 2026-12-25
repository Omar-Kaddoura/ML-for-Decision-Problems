"""Floor baseline: classifiers see only num_nodes, k, k/n (no embedding, no graph structure).
Reuses the main run's feature table, so dataset and splits are identical. Run from repo root with .venv."""
import csv, sys
from pathlib import Path
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parents[1] / "src"))
import fastmap_graph_ml_pipeline as P
rows = [r for r in csv.DictReader(open(R / "main" / "fastmap_features.csv")) if r["embedding"] == "fastmap_only"]
table = {"nk_only": [{"num_nodes": float(r["num_nodes"]), "k": float(r["k"]), "k_ratio": float(r["k_ratio"]),
                      "embedding_time_seconds": 0.0, "graph_path": r["graph_path"], "label": r["label"],
                      "embedding": "nk_only", "problem": r["problem"]} for r in rows]}
out = []
for c in ["random_forest", "svm_rbf", "logistic_regression", "mlp"]:
    for seed in range(42, 52):
        res, _ = P.evaluate_embeddings(table, c, 0.33, seed)
        for r in res: r["seed"] = seed
        out += res
P.write_csv(R / "nk_only" / "classifier_results.csv", out)
labels = [r["label"] for r in rows]
print("majority-class rate:", max(labels.count("Yes"), labels.count("No")) / len(labels))
