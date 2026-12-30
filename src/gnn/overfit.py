"""Diagnostic: accuracy on the training graphs themselves, to tell overfitting from underfitting."""
import json

import numpy as np

import data as D
from train import EPOCHS, Bank, run_group

VS, SEEDS = ["none", "random", "rwse", "fastmap", "fastmap_aug"], D.SEEDS[:3]

if __name__ == "__main__":
    jobs = [dict(variant=v, problem=p, seed=s, lr=4e-3, dropout=0.1, train=D.split(s)[0], test=D.split(s)[0])
            for v in VS for p in range(4) for s in SEEDS]
    (accs,), _ = run_group(Bank(), jobs, "gin", 4, "mlp", EPOCHS, 0)
    out = {v: float(np.mean([a for a, j in zip(accs, jobs) if j["variant"] == v])) for v in VS}
    (D.RESULTS / "gin_train_accuracy.json").write_text(json.dumps(out, indent=1))
    print("training-graph accuracy, GIN depth 4, lr 4e-3, 3 seeds:", {k: round(100 * x, 1) for k, x in out.items()})
