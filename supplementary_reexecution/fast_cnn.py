"""Fast, equivalent implementation of imbalanced-learn's CondensedNearestNeighbour
(n_neighbors=1, n_seeds_S=1) for large data sets.

imbalanced-learn refits a 1-NN model and re-predicts every majority sample each time a
sample is added to the store, which takes hours on ~45,000 rows.  The selection only
depends on, for every majority sample, whether its nearest stored neighbour is a
majority or a minority sample, so the same result is obtained by keeping two distance
arrays (nearest minority sample; nearest stored majority sample) and updating the second
one whenever a sample is added.  The loop below follows imbalanced-learn's code line by
line, including its skip rule.
"""
import numpy as np
from sklearn.utils import check_random_state
from sklearn.metrics import pairwise_distances_argmin_min


def cnn_fast(X, y, random_state=42):
    X = np.asarray(X, dtype=float); y = np.asarray(y)
    rs = check_random_state(random_state)
    classes, counts = np.unique(y, return_counts=True)
    # same choice as min(Counter(y), key=...): the smallest class (first seen wins a tie)
    first_seen = {c: int(np.flatnonzero(y == c)[0]) for c in classes}
    class_min = min(classes, key=lambda c: (counts[list(classes).index(c)], first_seen[c]))
    idx_min = np.flatnonzero(y == class_min)
    Xmin = X[idx_min]
    keep = []
    for target in classes:
        idx_maj = np.flatnonzero(y == target)
        if target == class_min:
            keep.append(idx_maj); continue
        S = X[idx_maj]
        seed = idx_maj[rs.randint(low=0, high=len(idx_maj), size=1)]
        # squared distance from every majority sample to its nearest minority sample
        arg, _ = pairwise_distances_argmin_min(S, Xmin)
        d_min = ((S - Xmin[arg]) ** 2).sum(axis=1)
        # ... and to the nearest stored majority sample (initially the seed only)
        d_maj = ((S - X[seed[0]]) ** 2).sum(axis=1)
        added_global = {int(seed[0])}
        added = [int(seed[0])]
        for i in range(len(idx_maj)):
            if i in added_global:            # imbalanced-learn's skip rule (global indices)
                continue
            if not (d_maj[i] < d_min[i]):    # nearest stored neighbour is a minority sample
                g = int(idx_maj[i])
                added.append(g); added_global.add(g)
                np.minimum(d_maj, ((S - S[i]) ** 2).sum(axis=1), out=d_maj)
        keep.append(np.array(added, dtype=int))
    return np.sort(np.concatenate(keep))
