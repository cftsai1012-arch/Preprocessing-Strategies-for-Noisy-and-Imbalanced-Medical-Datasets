"""Write the five cross-validation folds of a dataset in the file format read by the scripts in
original_experiments/.

The partition is the one used in the paper: stratified five-fold cross-validation, shuffled,
random seed 42 (scikit-learn StratifiedKFold), applied to the rows in the order produced by
supplementary_reexecution/load_data.py.

usage: python tools/make_folds.py <data_dir> <dataset> <out_dir>
  <data_dir>  folder with <dataset>.npz files written by supplementary_reexecution/load_data.py
  <out_dir>   the folds are written to <out_dir>/<dataset>/output/

Each file is a CSV without a header: column 0 is a sample ID (1-based row number), then the
features, and the last column is the class label (1 = minority class, 0 = majority class).
Files: fold_1_train.csv, fold_1_test.csv, ..., fold_5_train.csv, fold_5_test.csv.
"""
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

N_FOLDS, SEED = 5, 42


def main(data_dir, name, out_dir):
    d = np.load(os.path.join(data_dir, name + '.npz'))
    X, y = d['X'], d['y'].astype(int)
    ids = np.arange(1, len(y) + 1)
    table = np.column_stack([ids, X, y])
    dest = os.path.join(out_dir, name, 'output')
    os.makedirs(dest, exist_ok=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        for part, idx in (('train', tr), ('test', te)):
            path = os.path.join(dest, f'fold_{k}_{part}.csv')
            np.savetxt(path, table[idx], delimiter=',', fmt='%.17g')
    print(f'{name}: {len(y)} samples, {X.shape[1]} features -> {dest}')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
