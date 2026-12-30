"""Collapse the per-fold, per-setting results into one row per (dataset, method, classifier):
the hyper-parameter setting with the best mean AUC is reported (thesis rule)."""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hdlss_pipeline import metrics_from_cm

# On the two ~20k-feature datasets XGBoost was run with its default setting only (no search).
XGB_DEFAULT_ONLY = {'SMK_CAN_187', 'GLI_85'}
XGB_DEFAULT_KEY = 'learning_rate=0.3,max_depth=6,min_child_weight=1,n_estimators=100'


def summarize(res_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(res_dir, '*.results.jsonl'))):
        for line in open(path):
            r = json.loads(line)
            for clf in ('RF', 'XGB', 'SVM'):
                row = dict(dataset=r['dataset'], method=r['method'], clf=clf, ok=r['ok'],
                           n_features=(r['info'] or {}).get('n_features'),
                           n_train=float(np.mean(r['info']['n_train'])) if r['ok'] else None,
                           n_train_pos=float(np.mean(r['info']['n_train_pos'])) if r['ok'] else None)
                if r['ok']:
                    best = None
                    # settings available in every fold (single-class folds list the whole grid)
                    cfgs = [c for c in r['folds'][0][clf] if all(c in f[clf] for f in r['folds'])]
                    if not cfgs:
                        common = set.intersection(*(set(f[clf]) for f in r['folds']))
                        cfgs = sorted(common)
                    # settings whose solver hit the iteration cap in any fold are discarded
                    conv = [c for c in cfgs if not any((f[clf][c] or {}).get('not_converged') for f in r['folds'])]
                    for cfg in (conv or cfgs):
                        if clf == 'XGB' and r['dataset'] in XGB_DEFAULT_ONLY and cfg != XGB_DEFAULT_KEY:
                            continue
                        fr = [f[clf][cfg] for f in r['folds']]
                        if any(x is None for x in fr):
                            continue
                        auc = float(np.nanmean([x['auc'] for x in fr]))
                        if best is None or auc > best[0] + 1e-12:
                            best = (auc, cfg, fr)
                    if best:
                        ms = [metrics_from_cm(x['tp'], x['fp'], x['tn'], x['fn']) for x in best[2]]
                        row.update(auc=best[0], cfg=best[1], **{k: float(np.mean([m[k] for m in ms])) for k in ms[0]})
                        row.update(tp=sum(x['tp'] for x in best[2]), fp=sum(x['fp'] for x in best[2]),
                                   tn=sum(x['tn'] for x in best[2]), fn=sum(x['fn'] for x in best[2]))
                rows.append(row)
    return rows

if __name__ == '__main__':
    import pandas as pd
    df = pd.DataFrame(summarize(sys.argv[1]))
    df.to_csv(sys.argv[2], index=False)
    print(len(df), 'rows ->', sys.argv[2])
