# Preprocessing Strategies for Noisy and Imbalanced Medical Datasets: code

Code for the paper *Preprocessing Strategies for Noisy and Imbalanced Medical Datasets: A Comparative Study*
(Data Technologies and Applications).

The repository contains the code of the two sets of experiments reported in the paper:

| Folder | Produces in the paper | Software environment |
| --- | --- | --- |
| `original_experiments/` | AUC and F1 results of the FS, IS and FS–IS configurations (Tables 6–11 and 14–21) and the AUC/F1 tests in Table 26 | `requirements-original.txt` (Python 3.13.9) |
| `supplementary_reexecution/` | Recall values (Tables 22–25), recall tests in Table 26, and the resampling results (Tables 12–13) | `requirements-reexecution.txt` (verified with Python 3.13.18) |

`tools/make_folds.py` writes the cross-validation folds in the format read by `original_experiments/`.

No data, fold files or result tables are included.

## 1. Data

The ten datasets of Table 1 are public. `supplementary_reexecution/load_data.py` converts the raw files to
`<name>.npz` (X = features, y = 1 for the minority class and 0 for the majority class). It looks for files whose
names contain the following strings in the raw-data folder:

| Dataset | File name contains | Format |
| --- | --- | --- |
| Body signal of smoking | `Body_signal` | CSV with a `smoking` column |
| Drug_induced_Autoimmunity_Prediction | `Drug_induced` | CSV with `Label` and `SMILES` columns |
| darwin | `darwin` | CSV with `ID` and `class` columns |
| pd_speech_features | `pd_speech` | CSV with a `class` column |
| toxicity | `toxicity` | CSV with a `Class` column |
| colon, GLI_85 | `colon`, `GLI_85` | MATLAB `.mat` with `X` and `Y` |
| DLBCL, SMK_CAN_187, arcene | `DLBCL`, `SMK_CAN`, `arcene` | ARFF |

Notes: arcene must be the 200-instance version (as in the scikit-feature repository,
https://github.com/jundongl/scikit-feature); the rows of Drug_induced_Autoimmunity_Prediction are reordered (last 120
rows first) and the `id` columns of pd_speech_features and Body signal of smoking are kept as features, because only
this reproduces the data used in the original experiments.

```
python supplementary_reexecution/load_data.py <raw_data_folder> data
```

## 2. Validation procedure used in the paper

This is the procedure that produced the reported results (Sections 3.2.1 and 3.2.5 of the paper). It is **not** a
nested cross-validation.

1. **Partition.** Stratified five-fold cross-validation, shuffled, random seed 42 (`StratifiedKFold`).
2. **Selection on the training portion.** In each fold, every selector (MI, CART, GA, CNN, ENN, GA-IS) is run on the
   training portion only; the test fold is never resampled or reduced by instance selection.
3. **Consensus rule.** The number of folds in which each feature (or instance) is selected is counted. Features
   selected in at least the mean number of folds and instances selected in more than the mean number of folds (means
   over the items selected at least once) are kept, and this consensus subset is used in every fold. Because each test
   fold belongs to the training portions of the other four folds, it contributes to the consensus subset.
4. **Hyperparameters.** For each configuration and classifier, every candidate setting of Table 5 is trained on the
   five training portions and evaluated on the five test folds; the setting with the highest mean AUC is reported,
   and its F1 score (and recall) are taken from the same setting. There is no separate inner validation loop.
5. In the original experiments, the GA-based instance selection scores each candidate subset by its AUC on the test
   fold of the same iteration (see 3.2 below). The supplementary re-execution scores it within the training portion.

Steps 3–5 use information from the test folds, so the reported estimates are likely to be optimistic (paper,
Sections 3.2.1, 3.2.5 and 5).

## 3. Reproducing the original experiments (`original_experiments/`)

```
python -m venv venv-original && venv-original\Scripts\activate      # Python 3.13.9
python -m pip install -r requirements-original.txt
python tools/make_folds.py data colon folds          # writes folds/colon/output/fold_k_{train,test}.csv
```

Each script reads the fold folder named in its `fold_path` (or `fold_paths`, `fold_dir`) variable. The scripts still
contain the Windows paths of the original computer: edit the **last** assignment of that variable (Python uses the
last one) before running a script. Results and reduced folds are written to a sub-folder of the fold folder. The
original description of every script, organised by the thesis chapters, is in `original_experiments/README_zh.md`.

### 3.1 GA-based feature selection

`original_experiments/01_base_selection_methods/feature_selection/select_features_with_genetic_algorithm.py`

* DEAP `eaSimple`; population 40, 20 generations, crossover probability 0.6 (two-point), mutation probability 0.03
  (bit-flip, `indpb` = 1/number of features), tournament selection (size 3); seeded.
* Fitness: five-fold cross-validated AUC (`cross_val_score`) of a random forest with 100 trees on the training
  portion of the fold.
* The best chromosome of each fold is recorded and the consensus rule (section 2, step 3) gives the final features,
  which are then evaluated fold by fold.

### 3.2 GA-based instance selection

`original_experiments/01_base_selection_methods/instance_selection/select_instances_with_genetic_algorithm.py`

* Same GA settings, with bit-flip `indpb` = 0.05; seed 42.
* Fitness: AUC of a random forest (100 trees) trained on the candidate instance subset and evaluated on the test fold
  of the same iteration.
* The consensus rule gives `consensus_ids.csv`, which the ensemble scripts read.

CNN (`n_neighbors=1`, `n_seeds_S=1`) and ENN (`n_neighbors=3`) are in the same folder; MI (top 80% of features,
`discrete_features=False`) and CART (`SelectFromModel`) are in `feature_selection/`.

### 3.3 Ensembles, sequences, resampling and classifiers

* Ensembles: `02_experiment_one_combinations/ensemble_methods/` (`collect_three_*` → `build_*` → `prepare_nine_*` →
  `evaluate_nine_*`).
* FS → IS and IS → FS: `02_experiment_one_combinations/feature_then_instance_selection/` and
  `instance_then_feature_selection/` (one script per pair; run the first-stage selector first).
* Resampling: `04_experiment_two_combinations/resampling/` (SMOTE, ClusterCentroids, SMOTE-ENN; imbalanced-learn
  default `sampling_strategy="auto"`, SMOTE `k_neighbors = min(5, n_min − 1)`, random_state 42). These scripts only
  resample; chaining them with selection must be done by paths (see `README_zh.md`).
* Classifier tuning: `03_modeling_and_evaluation/grid_search/` (RF: 100/150/200 trees; XGBoost: all combinations of
  100/400/700 trees, learning rate 0.1/0.2/0.3, depth 3/6/10, min child weight 1/5/50; SVM: C = 1/10/100). The SVM
  script's kernel list contains only `"rbf"`; the experiments evaluated `"poly"` and `"rbf"`, so add `"poly"` to
  reproduce them. The setting with the highest mean AUC over the five test folds is reported.

There is no single entry point that rebuilds all tables.

## 4. Reproducing the supplementary re-execution (`supplementary_reexecution/`)

```
python -m pip install -r requirements-reexecution.txt
cd supplementary_reexecution
python load_data.py <raw_data_folder> data
python run_experiments.py . data results colon ABCD     # one dataset; check-pointed, can be restarted
python summarize.py results summary.csv
```

Stages: A = baseline and non-GA selectors, B = GA selectors and all ensembles, C = FS–IS sequences, D = resampling.
The GA is a NumPy implementation of DEAP's `eaSimple` with the settings above (`hdlss_pipeline.py`, functions
`fs_ga`, `is_ga` and `_ga`); its fitness is evaluated within the training portion (feature selection: a stratified
hold-out third of the training portion; instance selection: the training instances not selected).

The settings that differ from the original experiments, and the environment switches used for the reported runs
(XGBoost default setting only on SMK_CAN_187 and GLI_85, SVM iteration limit, no SVM on Body signal of smoking,
large-dataset simplifications), are listed in `README_reexecution_notes.md` and in Section 3.2.5 of the paper.

**Verification.** With the versions in `requirements-reexecution.txt` (Python 3.13.18), running stages A and B on
colon and DLBCL reproduces all 144 reported classifier-level AUC, F1 and recall values exactly; the comparison is in
`verification/recall_environment_check.csv` (lower-case columns: this run; upper-case columns: reported values).

## 5. Citation

Please cite the paper. The experiments are described in detail in: 林鈺惠 (2026). 多策略資料前處理之研究：結合特徵選取、
樣本選取與重採樣方法 [Master's thesis, Department of Information Management, National Central University].
