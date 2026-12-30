"""Load the ten uploaded datasets into clean numeric arrays (X, y) and save as .npz."""
import sys, os, io, re, numpy as np, pandas as pd
from scipy.io import loadmat, arff
U, OUT = sys.argv[1], sys.argv[2]
def find(sub):
    return os.path.join(U, [f for f in os.listdir(U) if sub in f][0])
def read_arff(path):
    """Minimal ARFF reader (handles string/nominal class attributes scipy cannot)."""
    names, types, rows, in_data = [], [], [], False
    with open(path, encoding='utf8', errors='replace') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('%'): continue
            low = line.lower()
            if in_data:
                rows.append([v.strip().strip("'\"") for v in line.split(',')])
            elif low.startswith('@attribute'):
                m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)", line, flags=re.I)
                names.append(m.group(1).strip("'\"")); types.append(m.group(2).strip())
            elif low.startswith('@data'):
                in_data = True
    return pd.DataFrame(rows, columns=names), list(zip(names, types))
info = {}
def save(name, X, y, note=''):
    X = np.asarray(X, dtype=float); y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    # label 1 = minority class (the "positive" class for recall), 0 = majority
    minority = classes[np.argmin(counts)]
    yb = (y == minority).astype(int)
    nan = int(np.isnan(X).sum())
    const = int((X.std(axis=0) == 0).sum())
    np.savez_compressed(os.path.join(OUT, name + '.npz'), X=X, y=yb)
    print(f"{name:40s} n={X.shape[0]:6d} p={X.shape[1]:6d} classes={dict(zip(classes.tolist(), counts.tolist()))} "
          f"IR={counts.max()/counts.min():.2f} minority={minority!r} NaN={nan} constant_cols={const} {note}")

# 1 Body signal of smoking
df = pd.read_csv(find('Body_signal'))
print('Body cols', len(df.columns), list(df.columns)[:3], '...', list(df.columns)[-4:])
y = df['smoking'].values
Xdf = df.drop(columns=['smoking'])
for c in Xdf.columns:
    if not pd.api.types.is_numeric_dtype(Xdf[c]):
        print('  encode', c, Xdf[c].unique()[:5]); Xdf[c] = pd.factorize(Xdf[c], sort=True)[0]
save('Body_signal_of_smoking_withID', Xdf.values, y, 'ID kept')
save('Body_signal_of_smoking', Xdf.drop(columns=['ID']).values, y, 'ID dropped')
# 2 Drug
df = pd.read_csv(find('Drug_induced'))
print('Drug cols', len(df.columns), [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])])
# The thesis baseline is reproduced only when the last 120 rows (the UCI test split) come first.
order = np.r_[np.arange(477, len(df)), np.arange(477)]
df = df.iloc[order].reset_index(drop=True)
save('Drug', df.drop(columns=['Label', 'SMILES']).values, df['Label'].values, 'rows reordered: last 120 first')
# 3 darwin
df = pd.read_csv(find('darwin'))
print('darwin cols', len(df.columns), list(df.columns)[:2], list(df.columns)[-2:])
save('darwin', df.drop(columns=['ID', 'class']).values, df['class'].values)
# 4 pd_speech
df = pd.read_csv(find('pd_speech'))
print('pd cols', len(df.columns), list(df.columns)[:3], list(df.columns)[-2:], 'unique ids', df['id'].nunique())
# The thesis counts 754 features, i.e. the patient id column is kept as a feature.
save('pd_speech', df.drop(columns=['class']).values, df['class'].values, 'id kept')
# 5 toxicity
df = pd.read_csv(find('toxicity'))
print('tox cols', len(df.columns), list(df.columns)[-2:])
save('toxicity', df.drop(columns=['Class']).values, df['Class'].values)
# 6 colon, 10 GLI_85
for nm in ['colon', 'GLI_85']:
    m = loadmat(find(nm)); print(nm, {k: v.shape for k, v in m.items() if not k.startswith('__')})
    save(nm, m['X'], m['Y'].ravel())
# 7 DLBCL, 9 SMK, 8 arcene
for nm, key in [('DLBCL', 'DLBCL'), ('SMK_CAN_187', 'SMK_CAN'), ('arcene', 'arcene')]:
    df, meta = read_arff(find(key))
    nonnum = [(n, t) for n, t in meta if t.lower() not in ('real', 'numeric')]
    print(nm, 'cols', len(meta), 'non-numeric attributes', nonnum)
    cls = nonnum[0][0]
    yv = df[cls].astype(str).values
    save(nm, df.drop(columns=[cls]).values, yv)
