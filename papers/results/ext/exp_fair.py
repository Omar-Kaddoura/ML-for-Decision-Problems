"""Two fairness checks at d = 8.  Usage: exp_fair.py <dataset_dir_name>  (repo root, .venv)
1. fastmap_shape43: FastMap with the Shape readout minus its 13 radius features, i.e. exactly the 43
   statistics that Node2Vec and DeepWalk get.
2. embedding seeds: FastMap, Node2Vec, DeepWalk + NN-Graph re-embedded with seeds 43 and 44 (papers: 42)."""
import os
from lib import *
name = sys.argv[1]
DATA, OUT = EXT / "data" / name, EXT / "out"
N_JOBS = int(os.environ.get("N_JOBS", 8))
E = ["fastmap_only", "fastmap_nn_b", "node2vec_nn_b", "deepwalk_nn_b"]


def build(seed):
    rows = P.build_embedding_feature_tables(P.load_manifest(DATA / "manifest.csv"), DATA, 8, False, False, seed, E)
    return {e: from_rows(f"{e}|s{seed}", rows[e]) for e in E}


T = dict(zip((42, 43, 44), run_parallel([(build, (s,)) for s in (42, 43, 44)], n_jobs=3)))
keep = [c for c in T[42]["fastmap_only"].cols if "radius" not in c and "small_lt" not in c and "margin" not in c]
print("Shape columns dropped:", [c for c in T[42]["fastmap_only"].cols if c not in keep], len(keep), flush=True)
tabs = [T[42]["fastmap_only"].select(keep, "fastmap_shape43")] + [T[s][e] for s in (43, 44) for e in E[1:]]
res = [r for rr, _ in run_parallel([(eval_standard, (t, c, s)) for t in tabs for c in CLFS for s in SEEDS], n_jobs=N_JOBS) for r in rr]
write_results(OUT / f"fair_{name}.csv", res)
print("DONE", len(res))
