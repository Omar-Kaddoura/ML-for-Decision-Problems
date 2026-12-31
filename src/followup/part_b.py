"""Part B, learned models on the GPU: part_b.py [group ...]   groups: check small reg pairs ref_<n>
Every run is skipped if its file exists in runs/."""
import sys

import engine as E
import sets as S
from part_b_defs import FAM, PAIRS, SIZES, name, small_train

VAR = [dict(name="none", pe="none"), dict(name="rwse", pe="rwse")]


def main(groups):
    banks = {}

    def bank(x):
        if x not in banks:
            banks[x] = E.Bank(x)
        return banks[x]

    ten, five = S.SEEDS, S.SEEDS[:5]
    for g in groups:
        if g == "check":
            E.run("B_check_er_gin", bank("small"), dict(arch="gin", raw=True), VAR[:1], small_train(["er"]), ten, 5, [bank("small")], problems=(0, 1, 2, 3))
        for arch in ("gin", "gps"):
            if g in ("small", "reg"):
                for f in FAM:
                    big = [bank(name(f, n)) for n in SIZES[f]]
                    for raw in (True, False):
                        E.run(f"B_{g}_{f}_{arch}_{'raw' if raw else 'norm'}", bank("small"), dict(arch=arch, raw=raw, reg=g == "reg"), VAR,
                              small_train([f]), ten if g == "small" else five, 3, [bank("small")] + big)
            if g == "pairs":
                for reg in (False, True):
                    for two in PAIRS:
                        for raw in (True, False):
                            E.run(f"B_pairs{'_reg' if reg else ''}_{'+'.join(two)}_{arch}_{'raw' if raw else 'norm'}", bank("small"),
                                  dict(arch=arch, raw=raw, reg=reg), VAR, small_train(two), five, 3, [bank("small")])
            if g.startswith("ref_") and not (arch == "gps" and int(g[4:]) >= 200):
                for f in FAM:
                    if int(g[4:]) in SIZES[f]:
                        b = bank(name(f, int(g[4:])))
                        for reg in (False, True):
                            E.run(f"B_ref{'_reg' if reg else ''}_{b.name}_{arch}", b, dict(arch=arch, raw=False, reg=reg), VAR,
                                  lambda s: S.split(s)[0], five, 3, [b])
                        banks.pop(b.name)


if __name__ == "__main__":
    main(sys.argv[1:])
