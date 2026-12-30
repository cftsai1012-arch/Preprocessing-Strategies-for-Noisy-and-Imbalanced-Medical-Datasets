# Recall re-run of the preprocessing experiments

Re-implementation of the thesis pipeline (feature selection, instance selection, their
ensembles and sequences, and resampling) that records minority-class precision and recall
in addition to AUC and weighted F1.

## Files
- `load_data.py` – converts the ten raw dataset files to `<name>.npz` (label 1 = minority class).
- `hdlss_pipeline.py` – selectors, genetic algorithm, resamplers, consensus rule, classifier grids.
- `fast_cnn.py` – fast equivalent of imbalanced-learn's CNN, used automatically for training folds above 20,000 rows.
- `run_experiments.py` – runs one dataset; check-pointed, so it can be stopped and restarted.
- `summarize.py` – one row per dataset x method x classifier (setting with best mean AUC).
- `build_tables.py` – prints summary tables; `build_workbook.py` – writes the Excel workbook.

## Requirements
Python 3.13, scikit-learn 1.9, xgboost 3.4, imbalanced-learn 0.14, numpy, pandas, scipy, openpyxl.

## Run
```
python load_data.py <folder_with_raw_files> data
python run_experiments.py . data results <dataset> ABCD
python build_tables.py results
```
Stages: A = baseline and non-GA selectors, B = GA selectors and all ensembles (Tables 6-9),
C = FS-IS sequences (Tables 10-11), D = resampling combinations (Tables 12-13).

Environment switches used in the reported runs:
- `XGB_MAX_TREES=100 XGB_DEFAULT_ONLY=1` for SMK_CAN_187 and GLI_85 (default XGBoost setting only).
- `SVM_MAX_ITER=1000000` for every run on Drug, for stage D on all datasets, and for the last six
  stage-C methods on pd_speech (the unscaled polynomial SVM can need tens of millions of iterations).
  Settings that hit the cap are discarded by `summarize.py`.
- `CLFS=RF,XGB` for Body signal of smoking (the SVM is not feasible on 55,692 unscaled rows); optionally
  `GA_JOBS=2 CLF_JOBS=2` to use two threads.
- Training folds above `LARGE_N` (20,000) rows automatically use the fast CNN, mini-batch k-means inside
  ClusterCentroids, and a cheaper GA fitness (`GA_MAX_SAMPLES=3000` rows per tree, `GA_VAL_ROWS=5000`).
- arcene: the 200-row `arcene.mat` from https://github.com/jundongl/scikit-feature (saved as `arcene200.npz`,
  label 1 = minority class).

Build the workbook:
```
python build_workbook.py results manuscript.md out.xlsx "FS=<datasets>;IS=<datasets>;SEQ=<datasets>;DR=<datasets>;BODY=Body" notes.json
```
`manuscript.md` is the manuscript converted with pandoc (used only for the reference columns).
