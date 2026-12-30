"""Stops unless the generated datasets are the papers' datasets (independent of paths and line endings)."""
import csv, hashlib, sys
from pathlib import Path
WANT = {"erdos_renyi_s1": "407660dd234dc97a", "barabasi_albert_s1": "3d010e0b286ae567", "watts_strogatz_s1": "2078d3bacf947998"}
for name in ["erdos_renyi_s1", "barabasi_albert_s1", "watts_strogatz_s1"]:
    d, h = Path(__file__).resolve().parent / "data" / name, hashlib.sha256()
    for f in sorted(d.glob("*.txt")):
        h.update((f.name + "\n" + "\n".join(f.read_text().split("\n"))).encode())
    for r in csv.DictReader(open(d / "manifest.csv")):
        name_ = r["graph_path"].replace("\\", "/").split("/")[-1]
        h.update(f"{name_},{r['problem']},{r['k']},{r['label']}\n".encode())
    got = h.hexdigest()[:16]
    print(name, got, "ok" if got == WANT.get(name) else "DIFFERENT FROM THE PAPER'S DATA")
    if got != WANT.get(name):
        sys.exit(1 if WANT else 0)
