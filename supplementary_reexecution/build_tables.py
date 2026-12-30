"""Build recall / precision / AUC / F1 tables that mirror manuscript Tables 6-13."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import summarize

FS_ROWS = [('Baseline', 'Baseline'), ('FS:CART', 'CART'), ('FS:MI', 'MI'), ('FS:GA', 'GA'),
           ('FS:CART|MI', 'C∪M'), ('FS:CART|GA', 'C∪G'), ('FS:GA|MI', 'G∪M'), ('FS:CART|MI|GA', 'C∪M∪G'),
           ('FS:CART&MI', 'C∩M'), ('FS:CART&GA', 'C∩G'), ('FS:GA&MI', 'G∩M'), ('FS:CART&MI&GA', 'C∩M∩G'), ('FS:C-M-G', 'C-M-G')]
IS_ROWS = [('Baseline', 'Baseline'), ('IS:ENN', 'ENN'), ('IS:CNN', 'CNN'), ('IS:GA', 'GA'),
           ('IS:ENN|CNN', 'E∪C'), ('IS:ENN|GA', 'E∪G'), ('IS:CNN|GA', 'C∪G'), ('IS:ENN|CNN|GA', 'E∪C∪G'),
           ('IS:ENN&CNN', 'E∩C'), ('IS:ENN&GA', 'E∩G'), ('IS:CNN&GA', 'C∩G'), ('IS:ENN&CNN&GA', 'E∩C∩G'), ('IS:E-C-G', 'E-C-G')]
SEQ_ROWS = [('Baseline', 'Baseline')] + \
           [(f'FSIS:{f}>{i}', f'{f} (FS) → {i} (IS)') for f in ('CART', 'MI', 'GA') for i in ('ENN', 'CNN', 'GA')] + \
           [(f'ISFS:{i}>{f}', f'{i} (IS) → {f} (FS)') for i in ('ENN', 'CNN', 'GA') for f in ('CART', 'MI', 'GA')]
RS = {'CC': 'CC', 'SMT': 'SMT', 'SMTE': 'SMTE'}
DR_ROWS = [('Baseline', 'Baseline')]
for base, lab in (('FS:C-M-G', 'C-M-G'), ('IS:ENN|GA', 'E∪G'), ('IS:ENN|CNN|GA', 'E∪C∪G'), ('FSIS:CART>ENN', 'CART+ENN'),
                  ('FSIS:GA>GA', 'GA(FS)+GA(IS)'), ('ISFS:GA>GA', 'GA(IS)+GA(FS)')):
    for k in ('CC', 'SMT', 'SMTE'):
        DR_ROWS.append((f'{base}>DR:{k}', f'{lab} → {RS[k]}'))
    for k in ('CC', 'SMT', 'SMTE'):
        DR_ROWS.append((f'DR:{k}>{base}', f'{RS[k]} → {lab}'))
TABLES = {'FS (Tables 6-7)': FS_ROWS, 'IS (Tables 8-9)': IS_ROWS, 'FS-IS (Tables 10-11)': SEQ_ROWS, 'Resampling (Tables 12-13)': DR_ROWS}
METRICS = [('recall', 'Recall'), ('precision', 'Precision'), ('auc', 'AUC'), ('f1_weighted', 'F1 (weighted)'), ('specificity', 'Specificity')]


def avg_table(df, rows, metric, datasets):
    """Mean over datasets for each method x classifier (methods that could not be run on a
    dataset are skipped, as in the manuscript), plus the classifier average and its rank."""
    out = []
    d = df[df.dataset.isin(datasets) & df.ok & df[metric].notna()] if metric in df else df.iloc[0:0]
    for key, label in rows:
        rec = {'Method': label}
        for clf in ('XGB', 'RF', 'SVM'):
            v = d[(d.method == key) & (d.clf == clf)][metric]
            rec[clf] = v.mean() if len(v) else np.nan
            rec[f'n_{clf}'] = int(len(v))
        vals = [rec[c] for c in ('XGB', 'RF', 'SVM') if not np.isnan(rec[c])]
        rec['Avg.'] = float(np.mean(vals)) if vals else np.nan
        out.append(rec)
    t = pd.DataFrame(out)
    t['Rank'] = t['Avg.'].rank(ascending=False, method='min')
    return t


def per_dataset(df, rows, metric, clf, datasets):
    d = df[(df.clf == clf) & df.ok]
    m = d.pivot_table(index='dataset', columns='method', values=metric, aggfunc='first')
    m = m.reindex(index=datasets, columns=[k for k, _ in rows])
    m.columns = [lab for _, lab in rows]
    m.loc['Avg.'] = m.mean()
    return m


if __name__ == '__main__':
    res_dir = sys.argv[1]
    df = pd.DataFrame(summarize(res_dir))
    datasets = sys.argv[2].split(',') if len(sys.argv) > 2 else sorted(df.dataset.unique())
    pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda v: f'{v:.3f}')
    for name, rows in TABLES.items():
        have = df[df.method.isin([k for k, _ in rows])]
        if have.method.nunique() <= 1:
            continue
        print(f'\n=== {name}: mean RECALL over {len(datasets)} datasets ===')
        print(avg_table(df, rows, 'recall', datasets).to_string(index=False))
