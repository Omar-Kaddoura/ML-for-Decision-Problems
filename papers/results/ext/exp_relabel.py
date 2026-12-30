"""Does vertex numbering help any embedding?  Usage: exp_relabel.py <dataset_dir_name>
FastMap breaks ties between pivots, and NN-Graph between equally near points, by vertex index. In BA and WS
graphs the generator's index carries structure (age, ring position). Every graph is relabelled by a random
permutation (answers do not change) and the comparison at d = 8 is repeated on the same splits."""
import os
import tempfile
from lib import *
name = sys.argv[1]
DATA, OUT = EXT / "data" / name, EXT / "out"
E = ["fastmap_only", "fastmap_nn_b", "node2vec_pure", "node2vec_nn_b", "deepwalk_pure", "deepwalk_nn_b"]
with tempfile.TemporaryDirectory() as tmp:
    for i, f in enumerate(sorted(DATA.glob("*.txt"))):
        head, *lines = f.read_text().split("\n")
        perm = np.random.default_rng(777_000 + i).permutation(int(head.split()[0])) + 1
        edges = [tuple(sorted(int(perm[int(v) - 1]) for v in l.split())) for l in lines if l.strip()]
        (Path(tmp) / f.name).write_text("\n".join([head] + [f"{a} {b}" for a, b in sorted(edges)]) + "\n")
    m = [dict(r, graph_path=str(Path(tmp) / Path(r["graph_path"]).name)) for r in P.load_manifest(DATA / "manifest.csv")]
    rows = P.build_embedding_feature_tables(m, Path(tmp), 8, False, False, 42, E)
tabs = [from_rows(f"{e}|relabel", rows[e]) for e in E]
res = [r for rr, _ in run_parallel([(eval_standard, (t, c, s)) for t in tabs for c in CLFS for s in SEEDS],
                                   n_jobs=int(os.environ.get("N_JOBS", 8))) for r in rr]
write_results(OUT / f"relabel_{name}.csv", res)
print("DONE", len(res))
