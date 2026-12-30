"""
Driver: runs every preprocessing method of Tables 6-13 on one dataset and stores
AUC, weighted F1, precision, recall (positive = minority class) for RF, XGB and SVM.

usage: python run_experiments.py <code_dir> <data_dir> <out_dir> <dataset> <stages>
       stages is any combination of the letters A B C D
         A  baseline + selectors that need no GA (CART, MI, ENN, CNN and their ensembles)
         B  GA feature / instance selection and every remaining ensemble   (Tables 6-9)
         C  FS->IS and IS->FS sequences                                   (Tables 10-11)
         D  combinations with resampling                                  (Tables 12-13)
Everything is check-pointed, so the script can be re-started at any time.
"""
import os, sys, json, time, pickle
import numpy as np

CODE, DATA, OUT, NAME, STAGES = sys.argv[1:6]
sys.path.insert(0, CODE)
import hdlss_pipeline as P
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

SVM_MAX_ITER = int(os.environ.get("SVM_MAX_ITER", "-1"))
XGB_MAX_TREES = int(os.environ.get("XGB_MAX_TREES", "700"))   # 100 skips the 400/700-tree read-outs
XGB_DEFAULT_ONLY = os.environ.get("XGB_DEFAULT_ONLY", "0") == "1"  # default XGB setting only (no search)
CLFS = os.environ.get("CLFS", "RF,XGB,SVM").split(",")              # e.g. "RF,XGB" skips the SVM
CLF_JOBS = int(os.environ.get("CLF_JOBS", "1"))                     # threads for RF / XGB evaluation
os.makedirs(OUT, exist_ok=True)
d = np.load(os.path.join(DATA, NAME + ".npz"))
X, y = d["X"], d["y"].astype(int)
N, Pn = X.shape
FOLDS = P.folds(y)
SEL_PATH = os.path.join(OUT, NAME + ".selections.pkl")
RES_PATH = os.path.join(OUT, NAME + ".results.jsonl")
LOG_PATH = os.path.join(OUT, NAME + ".log")
SEL = pickle.load(open(SEL_PATH, "rb")) if os.path.exists(SEL_PATH) else {}
DONE = set()
if os.path.exists(RES_PATH):
    for line in open(RES_PATH):
        try:
            DONE.add(json.loads(line)["method"])
        except Exception:
            pass


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {NAME} {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as fh:
        fh.write(line + "\n")


def cached(key, fn):
    if key not in SEL:
        t0 = time.time()
        SEL[key] = fn()
        tmp = SEL_PATH + ".tmp"
        pickle.dump(SEL, open(tmp, "wb")); os.replace(tmp, SEL_PATH)
        if time.time() - t0 >= 5 or "|fold=" not in key:
            log(f"selection {key} done in {time.time() - t0:.0f}s")
    return SEL[key]


def fold_cached(key, k, fn):
    """Per-fold checkpoint, used for the slow (GA / MI) selectors."""
    return cached(f"{key}|fold={k}", fn)


# ---------------------------------------------------------------- consensus selections
ALL_F = np.ones(Pn, bool)
ALL_I = np.ones(N, bool)


def fs_consensus(method, inst=None, tag="all"):
    """Feature consensus mask of `method`, run on each training fold (optionally restricted
    to the instances in `inst`)."""
    key = f"FS:{method}|inst={tag}"

    def run():
        counts = np.zeros(Pn)
        for k, (tr, _) in enumerate(FOLDS):
            rows = tr if inst is None else tr[inst[tr]]
            if len(rows) < 4 or len(np.unique(y[rows])) < 2:
                continue
            counts += fold_cached(key, k, lambda: P.FS[method](X[rows], y[rows]))
        return P.consensus(counts)
    return cached(key, run)


def is_consensus(method, feat=None, tag="all"):
    """Instance consensus mask of `method`, run on each training fold (optionally in the
    feature subspace `feat`)."""
    key = f"IS:{method}|feat={tag}"

    def run():
        counts = np.zeros(N)
        for k, (tr, _) in enumerate(FOLDS):
            Xtr = X[tr] if feat is None else X[tr][:, feat]
            if Xtr.shape[1] == 0:
                continue
            counts[tr[fold_cached(key, k, lambda: P.IS[method](Xtr, y[tr]))]] += 1
        return P.consensus(counts)
    return cached(key, run)


def combine(a, b, c, how):
    s = a.astype(int) + b.astype(int) + c.astype(int)
    return {"union": s >= 1, "inter": s == 3, "multi": s >= 2}[how]


# ---------------------------------------------------------------- classifier evaluation
def _cm(pred, yt):
    return dict(tp=int(((pred == 1) & (yt == 1)).sum()), fp=int(((pred == 1) & (yt == 0)).sum()),
                tn=int(((pred == 0) & (yt == 0)).sum()), fn=int(((pred == 0) & (yt == 1)).sum()))


def _auc(yt, s):
    return float(roc_auc_score(yt, s)) if len(np.unique(yt)) == 2 else float("nan")


def eval_fold(Xtr, ytr, Xte, yte):
    """All classifier settings on one fold -> {clf: {cfg_key: {auc,tp,fp,tn,fn}}}."""
    out = {"RF": {}, "XGB": {}, "SVM": {}}
    if len(np.unique(ytr)) < 2:
        # Only one class is left in the training fold: every model predicts that class
        # (constant score, AUC = 0.5).
        const = np.full(len(yte), int(ytr[0]))
        res = dict(auc=0.5, single_class=True, **_cm(const, yte))
        for clf, grid in P.GRIDS.items():
            for cfg in grid:
                out[clf][P.cfg_key(cfg)] = dict(res)
        return out
    # RF: one 200-tree forest; its first 100 / 150 trees are identical to the smaller forests
    rf = RandomForestClassifier(n_estimators=200, random_state=P.SEED, n_jobs=CLF_JOBS).fit(Xtr, ytr)
    probs = np.cumsum([t.predict_proba(Xte)[:, 1] for t in rf.estimators_], axis=0)
    for n in (100, 150, 200):
        p = probs[n - 1] / n
        out["RF"][P.cfg_key(dict(n_estimators=n))] = dict(auc=_auc(yte, p), **_cm((p > 0.5).astype(int), yte))
    # XGB: default setting trained once with 700 trees, read out at 100 / 400 / 700
    base = dict(P._XGB_DEFAULT)
    xgb = XGBClassifier(random_state=P.SEED, n_jobs=CLF_JOBS, tree_method="hist", verbosity=0,
                        **{**base, "n_estimators": XGB_MAX_TREES}).fit(Xtr, ytr)
    for n in [t for t in (100, 400, 700) if t <= XGB_MAX_TREES]:
        p = xgb.predict_proba(Xte, iteration_range=(0, n))[:, 1]
        out["XGB"][P.cfg_key({**base, "n_estimators": n})] = dict(auc=_auc(yte, p), **_cm((p > 0.5).astype(int), yte))
    for cfg in P.XGB_GRID:
        if cfg["n_estimators"] != 100 or cfg == base or XGB_DEFAULT_ONLY:
            continue
        m = XGBClassifier(random_state=P.SEED, n_jobs=CLF_JOBS, tree_method="hist", verbosity=0, **cfg).fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        out["XGB"][P.cfg_key(cfg)] = dict(auc=_auc(yte, p), **_cm((p > 0.5).astype(int), yte))
    # SVM: unscaled inputs, probability=True (AUC from predict_proba) as in the thesis
    for cfg in (P.SVM_GRID if "SVM" in CLFS else []):
        try:
            m = SVC(probability=True, random_state=P.SEED, gamma="scale", max_iter=SVM_MAX_ITER, **cfg).fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            out["SVM"][P.cfg_key(cfg)] = dict(auc=_auc(yte, p), **_cm(m.predict(Xte), yte))
            if getattr(m, "fit_status_", 0) == 1:      # stopped at the iteration cap
                out["SVM"][P.cfg_key(cfg)]["not_converged"] = True
        except Exception:
            # Platt scaling needs >= 5 samples per class; fall back to the decision function
            try:
                m = SVC(random_state=P.SEED, gamma="scale", max_iter=SVM_MAX_ITER, **cfg).fit(Xtr, ytr)
                out["SVM"][P.cfg_key(cfg)] = dict(auc=_auc(yte, m.decision_function(Xte)), no_platt=True,
                                                  **_cm(m.predict(Xte), yte))
            except Exception:
                out["SVM"][P.cfg_key(cfg)] = None
    return out


def evaluate(method, builder):
    """builder(k, tr) -> (Xtr, ytr, feat_mask) or None.  Writes one JSON line per method."""
    if method in DONE:
        return
    t0 = time.time()
    per_fold, ok, info = [], True, {}
    for k, (tr, te) in enumerate(FOLDS):
        b = builder(k, tr)
        if b is None:
            ok = False; break
        Xtr, ytr, feat = b
        if len(ytr) < 1 or feat.sum() == 0:
            ok = False; break
        info.setdefault("n_train", []).append(int(len(ytr)))
        info.setdefault("n_train_pos", []).append(int(ytr.sum()))
        info["n_features"] = int(feat.sum())
        per_fold.append(eval_fold(Xtr, ytr, X[te][:, feat], y[te]))
    rec = dict(dataset=NAME, method=method, ok=ok, info=info, seconds=None, folds=per_fold if ok else None)
    rec["seconds"] = round(time.time() - t0, 1)
    with open(RES_PATH, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    DONE.add(method)
    log(f"evaluated {method:34s} ok={ok} features={info.get('n_features')} train={info.get('n_train')} "
        f"pos={info.get('n_train_pos')} {rec['seconds']}s")


def simple_builder(feat=None, inst=None, resampler=None):
    feat = ALL_F if feat is None else feat

    def build(k, tr):
        rows = tr if inst is None else tr[inst[tr]]
        Xtr, ytr = X[rows][:, feat], y[rows]
        if feat.sum() == 0 or len(rows) < 1:
            return None
        if resampler and len(np.unique(ytr)) == 2:
            r = P.resample(resampler, Xtr, ytr)
            if r is None:
                return None
            Xtr, ytr = r
        return Xtr, ytr, feat
    return build


FSN = ("CART", "MI", "GA")
ISN = ("ENN", "CNN", "GA")
PAIRS_F = (("CART", "MI"), ("CART", "GA"), ("GA", "MI"))
PAIRS_I = (("ENN", "CNN"), ("ENN", "GA"), ("CNN", "GA"))


def fs_set(name):
    """Consensus feature mask for a single or ensemble FS method name such as 'CART', 'CART|MI',
    'CART&GA', 'CART|MI|GA', 'CART&MI&GA', 'C-M-G'."""
    if name in FSN:
        return fs_consensus(name)
    if name == "C-M-G":
        return combine(*(fs_consensus(m) for m in FSN), "multi")
    op = "|" if "|" in name else "&"
    parts = [fs_consensus(m) for m in name.split(op)]
    out = parts[0].copy()
    for p_ in parts[1:]:
        out = (out | p_) if op == "|" else (out & p_)
    return out


def is_set(name):
    if name in ISN:
        return is_consensus(name)
    if name == "E-C-G":
        return combine(*(is_consensus(m) for m in ISN), "multi")
    op = "|" if "|" in name else "&"
    parts = [is_consensus(m) for m in name.split(op)]
    out = parts[0].copy()
    for p_ in parts[1:]:
        out = (out | p_) if op == "|" else (out & p_)
    return out


FS_METHODS_NOGA = ["CART", "MI", "CART|MI", "CART&MI"]
FS_METHODS_GA = ["GA", "CART|GA", "GA|MI", "CART|MI|GA", "CART&GA", "GA&MI", "CART&MI&GA", "C-M-G"]
IS_METHODS_NOGA = ["ENN", "CNN", "ENN|CNN", "ENN&CNN"]
IS_METHODS_GA = ["GA", "ENN|GA", "CNN|GA", "ENN|CNN|GA", "ENN&GA", "CNN&GA", "ENN&CNN&GA", "E-C-G"]

# ================================================================ stage A / B
if "A" in STAGES:
    evaluate("Baseline", simple_builder())
    for m in FS_METHODS_NOGA:
        evaluate("FS:" + m, simple_builder(feat=fs_set(m)))
    for m in IS_METHODS_NOGA:
        evaluate("IS:" + m, simple_builder(inst=is_set(m)))

if "B" in STAGES:
    for m in FS_METHODS_GA:
        evaluate("FS:" + m, simple_builder(feat=fs_set(m)))
    for m in IS_METHODS_GA:
        evaluate("IS:" + m, simple_builder(inst=is_set(m)))

# ================================================================ stage C: sequences
def fsis(f, i):
    """FS -> IS : consensus features of f, then consensus instances of i in that subspace."""
    F = fs_consensus(f)
    if F.sum() == 0:
        return F, None
    return F, is_consensus(i, feat=F, tag=f"FS:{f}")


def isfs(i, f):
    """IS -> FS : consensus instances of i, then consensus features of f on those instances."""
    I = is_consensus(i)
    if I.sum() < 4 or len(np.unique(y[I])) < 2:
        return None, I
    return fs_consensus(f, inst=I, tag=f"IS:{i}"), I


def seq_order():
    # non-GA pairs first so that partial results arrive early
    pairs = [(a, b) for a in FSN for b in ISN]
    return sorted(pairs, key=lambda p_: (p_[0] == "GA") + (p_[1] == "GA"))


if "C" in STAGES:
    for f, i in seq_order():
        F, I = fsis(f, i)
        evaluate(f"FSIS:{f}>{i}", (lambda k, tr: None) if I is None else simple_builder(feat=F, inst=I))
    for f, i in seq_order():
        F, I = isfs(i, f)
        evaluate(f"ISFS:{i}>{f}", (lambda k, tr: None) if F is None else simple_builder(feat=F, inst=I))

# ================================================================ stage D: resampling
RS_CACHE = {}


def resampled(kind, k, tr):
    key = (kind, k)
    if key not in RS_CACHE:
        RS_CACHE[key] = P.resample(kind, X[tr], y[tr])
    return RS_CACHE[key]


def dr_fs_consensus(kind, method, pre_is=None):
    """FS `method` on each resampled training fold (optionally after per-fold instance
    selection `pre_is`), combined with the average-frequency consensus."""
    tag = f"DR:{kind}" + (f">IS:{pre_is}" if pre_is else "")

    def run():
        counts = np.zeros(Pn)
        for k, (tr, _) in enumerate(FOLDS):
            r = resampled(kind, k, tr)
            if r is None:
                return None
            Xr, yr = r
            if pre_is:
                keep = dr_is_fold(kind, pre_is, k, tr)
                Xr, yr = Xr[keep], yr[keep]
            if len(yr) < 4 or len(np.unique(yr)) < 2:
                continue
            counts += fold_cached(f"FS:{method}|{tag}", k, lambda: P.FS[method](Xr, yr))
        return P.consensus(counts)
    return cached(f"FS:{method}|{tag}", run)


def dr_is_fold(kind, method, k, tr, feat=None, ftag="all"):
    """Instance selection on ONE resampled training fold (synthetic samples have no identity
    across folds, so the cross-fold consensus cannot be formed here)."""
    def run():
        Xr, yr = resampled(kind, k, tr)
        Xs = Xr if feat is None else Xr[:, feat]
        return P.IS[method](Xs, yr)
    return cached(f"IS:{method}|DR:{kind}|feat={ftag}|fold={k}", run)


def stage_d():
    for kind in ("SMT", "CC", "SMTE"):
        # ---- feature selection base: C-M-G
        F = fs_set("C-M-G")
        evaluate(f"FS:C-M-G>DR:{kind}", simple_builder(feat=F, resampler=kind))
        # ---- instance selection bases
        for base in ("ENN|GA", "ENN|CNN|GA"):
            evaluate(f"IS:{base}>DR:{kind}", simple_builder(inst=is_set(base), resampler=kind))
        # ---- sequences then resampling
        F, I = fsis("CART", "ENN")
        evaluate(f"FSIS:CART>ENN>DR:{kind}", (lambda k, tr: None) if I is None else simple_builder(feat=F, inst=I, resampler=kind))
        F, I = fsis("GA", "GA")
        evaluate(f"FSIS:GA>GA>DR:{kind}", (lambda k, tr: None) if I is None else simple_builder(feat=F, inst=I, resampler=kind))
        F, I = isfs("GA", "GA")
        evaluate(f"ISFS:GA>GA>DR:{kind}", (lambda k, tr: None) if F is None else simple_builder(feat=F, inst=I, resampler=kind))

    for kind in ("SMT", "CC", "SMTE"):
        ok = all(resampled(kind, k, tr) is not None for k, (tr, _) in enumerate(FOLDS))

        # ---- DR -> CART -> ENN (no GA)
        def b_cart_enn(k, tr, kind=kind):
            F = dr_fs_consensus(kind, "CART")
            if F is None or F.sum() == 0:
                return None
            Xr, yr = resampled(kind, k, tr)
            keep = dr_is_fold(kind, "ENN", k, tr, feat=F, ftag="FS:CART")
            return Xr[keep][:, F], yr[keep], F
        evaluate(f"DR:{kind}>FSIS:CART>ENN", b_cart_enn if ok else (lambda k, tr: None))

        # ---- DR -> C-M-G
        def b_cmg(k, tr, kind=kind):
            masks = [dr_fs_consensus(kind, m) for m in FSN]
            if any(m is None for m in masks):
                return None
            F = combine(*masks, "multi")
            Xr, yr = resampled(kind, k, tr)
            return Xr[:, F], yr, F
        evaluate(f"DR:{kind}>FS:C-M-G", b_cmg if ok else (lambda k, tr: None))

        # ---- DR -> IS ensembles (per-fold unions)
        for base, members in (("ENN|GA", ("ENN", "GA")), ("ENN|CNN|GA", ("ENN", "CNN", "GA"))):
            def b_is(k, tr, kind=kind, members=members):
                Xr, yr = resampled(kind, k, tr)
                keep = np.zeros(len(yr), bool)
                for m in members:
                    keep[dr_is_fold(kind, m, k, tr)] = True
                return Xr[keep], yr[keep], ALL_F
            evaluate(f"DR:{kind}>IS:{base}", b_is if ok else (lambda k, tr: None))

        # ---- DR -> GA(FS) -> GA(IS)
        def b_gg_fsis(k, tr, kind=kind):
            F = dr_fs_consensus(kind, "GA")
            if F is None or F.sum() == 0:
                return None
            Xr, yr = resampled(kind, k, tr)
            keep = dr_is_fold(kind, "GA", k, tr, feat=F, ftag="FS:GA")
            return Xr[keep][:, F], yr[keep], F
        evaluate(f"DR:{kind}>FSIS:GA>GA", b_gg_fsis if ok else (lambda k, tr: None))

        # ---- DR -> GA(IS) -> GA(FS)
        def b_gg_isfs(k, tr, kind=kind):
            F = dr_fs_consensus(kind, "GA", pre_is="GA")
            if F is None or F.sum() == 0:
                return None
            Xr, yr = resampled(kind, k, tr)
            keep = dr_is_fold(kind, "GA", k, tr)
            return Xr[keep][:, F], yr[keep], F
        evaluate(f"DR:{kind}>ISFS:GA>GA", b_gg_isfs if ok else (lambda k, tr: None))


if "D" in STAGES:
    stage_d()

log(f"stages {STAGES} finished")
