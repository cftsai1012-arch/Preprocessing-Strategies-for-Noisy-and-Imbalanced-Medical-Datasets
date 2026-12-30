"""
Re-implementation of the preprocessing experiments described in the thesis
(feature selection, instance selection, their ensembles and sequences, and
resampling), recording precision / recall in addition to AUC and F1.

Protocol (thesis Chapter 3):
  * 5-fold cross-validation; every selection / resampling step sees training data only.
  * "Average-frequency selection framework": a selector is run on each fold's
    training data, the number of folds in which each feature (or instance) is
    selected is counted, and the consensus set keeps the items whose count is
    strictly greater than the mean count (mean over items selected at least once).
    Each fold's training set is then
    rebuilt from the consensus set and the classifier is tested on the held-out fold.
  * Feature selectors : MI (top 80 %), GA (RF fitness, AUC), CART (SelectFromModel).
  * Instance selectors: ENN (k=3), CNN (k=1), GA (RF fitness, AUC)   [imbalanced-learn].
  * Classifiers       : RF, XGBoost, SVM; the hyper-parameter setting with the best
    mean AUC is reported (as in the thesis).

The positive class is always the MINORITY class of the full dataset (label 1).
"""
import os, sys, json, time, pickle, warnings, itertools
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif, SelectFromModel, SelectPercentile
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.under_sampling import EditedNearestNeighbours, CondensedNearestNeighbour, ClusterCentroids
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

warnings.filterwarnings("ignore")
SEED = 42
N_FOLDS = 5

# ---- large-data shortcuts -------------------------------------------------------------
# Training folds with more than LARGE_N rows (only "Body signal of smoking") use:
#   * an equivalent fast implementation of CNN (fast_cnn.py; identical selections),
#   * MiniBatchKMeans inside ClusterCentroids,
#   * a cheaper GA fitness: each tree of the fitness forest is grown on GA_MAX_SAMPLES
#     sampled rows and the AUC is computed on at most GA_VAL_ROWS held-out rows.
LARGE_N = int(os.environ.get("LARGE_N", "20000"))
GA_MAX_SAMPLES = int(os.environ.get("GA_MAX_SAMPLES", "3000"))
GA_VAL_ROWS = int(os.environ.get("GA_VAL_ROWS", "5000"))
GA_JOBS = int(os.environ.get("GA_JOBS", "1"))

# ----------------------------------------------------------------------------
# Classifiers and hyper-parameter settings (thesis Table 3-6)
# ----------------------------------------------------------------------------
RF_GRID = [dict(n_estimators=n) for n in (100, 150, 200)]
SVM_GRID = [dict(C=c, kernel=k) for c in (1, 10, 100) for k in ("rbf", "poly")]
_XGB_DEFAULT = dict(n_estimators=100, learning_rate=0.3, max_depth=6, min_child_weight=1)
# one-factor-at-a-time around the defaults (a full 81-point grid is not affordable here)
XGB_GRID = [dict(_XGB_DEFAULT)]
for key, values in (("n_estimators", (400, 700)), ("learning_rate", (0.1, 0.2)),
                    ("max_depth", (3, 10)), ("min_child_weight", (5, 50))):
    for v in values:
        cfg = dict(_XGB_DEFAULT); cfg[key] = v; XGB_GRID.append(cfg)
GRIDS = {"RF": RF_GRID, "XGB": XGB_GRID, "SVM": SVM_GRID}


def make_clf(name, cfg):
    if name == "RF":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **cfg)
    if name == "XGB":
        return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", verbosity=0, **cfg)
    if name == "SVM":
        return SVC(random_state=SEED, gamma="scale", **cfg)
    raise ValueError(name)


def cfg_key(cfg):
    return ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))


def score_fold(name, cfg, Xtr, ytr, Xte, yte, scale_svm=True):
    """Fit one classifier on one fold; return AUC and the confusion matrix (positive = 1)."""
    if len(np.unique(ytr)) < 2 or Xtr.shape[1] == 0 or len(ytr) < 2:
        return None
    if name == "SVM" and scale_svm:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf = make_clf(name, cfg).fit(Xtr, ytr)
    if name == "SVM":
        s = clf.decision_function(Xte)
    else:
        s = clf.predict_proba(Xte)[:, 1]
    pred = clf.predict(Xte)
    auc = float(roc_auc_score(yte, s)) if len(np.unique(yte)) == 2 else float("nan")
    tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
    tn = int(((pred == 0) & (yte == 0)).sum()); fn = int(((pred == 0) & (yte == 1)).sum())
    return dict(auc=auc, tp=tp, fp=fp, tn=tn, fn=fn)


# ----------------------------------------------------------------------------
# Metrics derived from a confusion matrix
# ----------------------------------------------------------------------------
def metrics_from_cm(tp, fp, tn, fn):
    def f1(tp_, fp_, fn_):
        d = 2 * tp_ + fp_ + fn_
        return 2 * tp_ / d if d else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1_pos = f1(tp, fp, fn); f1_neg = f1(tn, fn, fp)
    n_pos, n_neg = tp + fn, tn + fp
    return dict(recall=rec, precision=prec, specificity=spec, f1_pos=f1_pos,
                f1_macro=(f1_pos + f1_neg) / 2,
                f1_weighted=(f1_pos * n_pos + f1_neg * n_neg) / (n_pos + n_neg),
                gmean=(rec * spec) ** 0.5)


# ----------------------------------------------------------------------------
# Single selectors (run on ONE training fold)
# ----------------------------------------------------------------------------
def fs_mi(X, y):
    sel = SelectPercentile(lambda a, b: mutual_info_classif(a, b, n_neighbors=3, random_state=SEED),
                           percentile=80).fit(X, y)
    return sel.get_support()


def fs_cart(X, y):
    sel = SelectFromModel(DecisionTreeClassifier(criterion="gini", random_state=SEED)).fit(X, y)
    return sel.get_support()


def _ga(n_bits, fitness, rng, pop_size=40, n_gen=20, cxpb=0.6, mutpb=0.03, indpb=0.05, tournsize=3):
    """Binary GA following DEAP's eaSimple: tournament selection, two-point crossover,
    bit-flip mutation.  `fitness(mask) -> float`.  Returns the best mask ever evaluated."""
    cache = {}

    def evaluate(ind):
        key = np.packbits(ind).tobytes()
        if key not in cache:
            cache[key] = fitness(ind)
        return cache[key]

    pop = rng.random((pop_size, n_bits)) < 0.5
    fit = np.array([evaluate(ind) for ind in pop])
    best, best_fit = pop[int(np.argmax(fit))].copy(), float(fit.max())
    for _ in range(n_gen):
        chosen = [max(rng.integers(0, pop_size, tournsize), key=lambda i: fit[i]) for _ in range(pop_size)]
        off = pop[chosen].copy(); off_fit = fit[chosen].copy(); dirty = np.zeros(pop_size, bool)
        for i in range(0, pop_size - 1, 2):
            if rng.random() < cxpb and n_bits > 2:
                a, b = sorted(rng.choice(np.arange(1, n_bits), 2, replace=False))
                tmp = off[i, a:b].copy(); off[i, a:b] = off[i + 1, a:b]; off[i + 1, a:b] = tmp
                dirty[i] = dirty[i + 1] = True
        for i in range(pop_size):
            if rng.random() < mutpb:
                flip = rng.random(n_bits) < indpb
                off[i, flip] = ~off[i, flip]; dirty[i] = True
        for i in np.where(dirty)[0]:
            off_fit[i] = evaluate(off[i])
        pop, fit = off, off_fit
        if fit.max() > best_fit:
            best, best_fit = pop[int(np.argmax(fit))].copy(), float(fit.max())
    return best


def _rf_auc(Xtr, ytr, Xva, yva, large=False):
    if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2 or Xtr.shape[1] == 0:
        return 0.0
    kw = dict(max_samples=min(GA_MAX_SAMPLES, len(ytr))) if large else {}
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=GA_JOBS, **kw).fit(Xtr, ytr)
    return float(roc_auc_score(yva, rf.predict_proba(Xva)[:, 1]))


def fs_ga(X, y, seed=SEED):
    """Wrapper feature selection: GA over feature masks, fitness = RF AUC on a
    stratified hold-out third of the training fold."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    try:
        a, b = train_test_split(idx, test_size=1 / 3, stratify=y, random_state=seed)
    except ValueError:
        a, b = train_test_split(idx, test_size=1 / 3, random_state=seed)
    large = len(y) > LARGE_N
    if large:
        b = b[:GA_VAL_ROWS]
    Xa, ya, Xb, yb = X[a], y[a], X[b], y[b]

    def fitness(mask):
        if not mask.any():
            return 0.0
        return _rf_auc(Xa[:, mask], ya, Xb[:, mask], yb, large)
    return _ga(X.shape[1], fitness, rng)


def is_ga(X, y, seed=SEED):
    """Hybrid instance selection: GA over instance masks, fitness = AUC of an RF
    trained on the selected instances and tested on the remaining training instances."""
    rng = np.random.default_rng(seed)
    large = len(y) > LARGE_N
    order = np.random.default_rng(seed + 1).permutation(len(y))   # fixed scoring order (large data)

    def fitness(mask):
        if mask.all() or not mask.any():
            return 0.0
        if large:
            val = order[~mask[order]][:GA_VAL_ROWS]
            return _rf_auc(X[mask], y[mask], X[val], y[val], True)
        return _rf_auc(X[mask], y[mask], X[~mask], y[~mask])
    return np.where(_ga(len(y), fitness, rng))[0]


def is_enn(X, y):
    enn = EditedNearestNeighbours(n_neighbors=3)
    enn.fit_resample(X, y)
    return np.sort(enn.sample_indices_)


def is_cnn(X, y):
    if len(y) > LARGE_N:
        from fast_cnn import cnn_fast          # same selections as imbalanced-learn, much faster
        return cnn_fast(X, y, random_state=SEED)
    cnn = CondensedNearestNeighbour(n_neighbors=1, n_seeds_S=1, random_state=SEED)
    cnn.fit_resample(X, y)
    return np.sort(cnn.sample_indices_)


FS = {"CART": fs_cart, "MI": fs_mi, "GA": fs_ga}
IS = {"ENN": is_enn, "CNN": is_cnn, "GA": is_ga}


# ----------------------------------------------------------------------------
# Resampling (thesis Table 3-5)
# ----------------------------------------------------------------------------
def resample(kind, X, y):
    n_min = int(np.bincount(y).min()) if len(np.unique(y)) == 2 else 0
    if len(np.unique(y)) < 2 or n_min < 2:
        return None
    k = max(1, min(5, n_min - 1))
    try:
        if kind == "SMT":
            return SMOTE(k_neighbors=k, random_state=SEED).fit_resample(X, y)
        if kind == "CC":
            if len(y) > LARGE_N:
                from sklearn.cluster import MiniBatchKMeans
                est = MiniBatchKMeans(n_init=1, random_state=SEED, batch_size=4096)
                return ClusterCentroids(estimator=est, random_state=SEED).fit_resample(X, y)
            return ClusterCentroids(random_state=SEED).fit_resample(X, y)
        if kind == "SMTE":
            return SMOTEENN(smote=SMOTE(k_neighbors=k, random_state=SEED), random_state=SEED).fit_resample(X, y)
    except Exception:
        return None
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Average-frequency consensus
# ----------------------------------------------------------------------------
def consensus(counts):
    """Average-frequency consensus: keep the items whose selection count is strictly greater
    than the mean count, the mean being taken over the items selected at least once
    (total selections / number of distinct selected items).  This rule reproduces the
    reduction rates reported in the thesis (appendix tables 7 and 14)."""
    counts = np.asarray(counts, float)
    if not (counts > 0).any():
        return np.zeros(len(counts), bool)
    return counts > counts[counts > 0].mean()


def folds(y):
    return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
