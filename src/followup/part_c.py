"""Part C, the learnable readout: part_c.py [group ...]   groups: small reg pairs ref"""
import sys

import engine as E
import sets as S
from part_b_defs import FAM, PAIRS, SIZES, name, small_train

MAIN = [dict(name="fastmap", pe="fastmap", aug=1), dict(name="edges", pe="none", use="edges"),
        dict(name="node2vec", pe="node2vec", aug=1), dict(name="deepwalk", pe="deepwalk", aug=1)]
ABL = [dict(name="fixed", pe="fastmap"), dict(name="coords", pe="fastmap", aug=1, use="coords"),
       dict(name="shuffled", pe="fastmap", aug=1, shuffle=1)]
ATT = [dict(name="attention", pe="fastmap", aug=1)]


def main(groups):
    small, ten, five = E.Bank("small"), S.SEEDS, S.SEEDS[:5]
    for g in groups:
        if g in ("small", "reg"):
            for f in FAM:
                ev = [small] + [E.Bank(name(f, n)) for n in SIZES[f]]
                for tag, raw, vs, kw in (("norm", False, MAIN, {}), ("raw", True, MAIN, {}), ("abl", False, ABL, {}), ("att", False, ATT, dict(pool="att"))):
                    E.run(f"C_{g}_{f}_{tag}", small, dict(arch="pair", raw=raw, reg=g == "reg", **kw), vs, small_train([f]),
                          ten if g == "small" else five, 3, ev, draws=(0, 1, 2))
        if g == "pairs":
            for reg in (False, True):
                for two in PAIRS:
                    E.run(f"C_pairs{'_reg' if reg else ''}_{'+'.join(two)}_norm", small, dict(arch="pair", raw=False, reg=reg), MAIN, small_train(two), five, 3, [small])
        if g == "ref":
            for reg in (False, True):
                for f in FAM:
                    b = E.Bank(name(f, 50))
                    E.run(f"C_ref{'_reg' if reg else ''}_{b.name}", b, dict(arch="pair", raw=False, reg=reg), MAIN[:2], lambda s: S.split(s)[0], five, 3, [b])


if __name__ == "__main__":
    main(sys.argv[1:])
