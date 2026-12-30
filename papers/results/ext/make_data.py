"""Regenerate datasets into persistent folders (the pipeline uses temp dirs).
Usage: make_data.py <graph_type> <dataset_seed>  -> papers/results/ext/data/<graph_type>_s<seed>/"""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parents[2] / "src"))
import fastmap_graph_ml_pipeline as P

gt, seed = sys.argv[1], int(sys.argv[2])
out = R / "data" / f"{gt}_s{seed}"
t = time.time()
P.create_generated_dataset(out, num_graphs=500, dataset_seed=seed,
                           problems=["vertex_cover", "independent_set", "dominating_set", "clique"],
                           k_radius=2, graph_type=gt)
print(f"{gt} s{seed} done in {time.time()-t:.0f}s", flush=True)
