"""Training sets and sizes of part B, shared by the CPU and GPU scripts."""
import numpy as np

import sets as S

FAM = {"er": 0, "ba": 1, "ws": 2}
SIZES = {"er": (50, 100), "ba": (50, 100, 200, 500), "ws": (50, 100, 200)}
PAIRS = (("er", "ba"), ("er", "ws"), ("ba", "ws"))


def name(f, n):
    return f"{S.SHORT[f]}_{n}"


def small_train(fams):
    """335 published graphs: the training part of a split, or half of it from each of two families."""
    def f(seed):
        tr = S.split(seed)[0]
        if len(fams) == 1:
            return tr + 500 * FAM[fams[0]]
        return np.concatenate([tr[:168] + 500 * FAM[fams[0]], tr[168:] + 500 * FAM[fams[1]]])
    return f
