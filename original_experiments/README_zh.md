# 多策略資料前處理之研究：結合特徵選取、樣本選取與重採樣方法

**A Study of Multi-Strategy Data Preprocessing: Integrating Feature Selection, Instance Selection, and Resampling Methods**


## 論文實驗與程式入口總覽

| 論文章節 | 實驗內容 | 對應資料夾 | 入口腳本或執行方式 |
| --- | --- | --- | --- |
| 3.2.1 | 未前處理的 Baseline | `03_modeling_and_evaluation/feature_model_evaluation/` | `evaluate_random_forest_cross_validation.py`、`evaluate_svm_cross_validation.py`；本目錄沒有可直接套用全部資料集的 XGBoost Baseline 專用腳本。 |
| 3.2.2 | 單一特徵選取：CART、MI、GA | `01_base_selection_methods/feature_selection/` | `select_features_with_cart.py`、`select_features_with_mutual_information.py`、`select_features_with_genetic_algorithm.py`。 |
| 3.2.3 | 單一樣本選取：CNN、ENN、GA | `01_base_selection_methods/instance_selection/` | `select_instances_with_condensed_nearest_neighbor.py`、`select_instances_with_edited_nearest_neighbors.py`、`select_instances_with_genetic_algorithm.py`。 |
| 3.2.4 | 特徵選取平行集成，9 種集合組合 | `02_experiment_one_combinations/ensemble_methods/` | 依序執行 `collect_three_feature_selection_results.py` → `build_feature_ensemble_subsets.py` → `prepare_nine_feature_ensemble_datasets.py`；評估腳本為 `evaluate_nine_feature_ensembles.py`。 |
| 3.2.5 | 樣本選取平行集成，9 種集合組合 | `02_experiment_one_combinations/ensemble_methods/` | `collect_three_instance_selection_results.py`、`build_instance_ensemble_subsets_from_ids.py`／`build_instance_ensemble_subsets_from_outputs.py`、`prepare_nine_instance_ensemble_datasets.py`、`evaluate_nine_instance_ensembles.py`；實際使用時須先完成清單及路徑設定。 |
| 3.2.6 | 序列式 FS → IS，9 種組合 | `02_experiment_one_combinations/feature_then_instance_selection/` | 依下方「FS → IS 對照表」選擇一支腳本。 |
| 3.2.7 | 序列式 IS → FS，9 種組合 | `02_experiment_one_combinations/instance_then_feature_selection/` | 依下方「IS → FS 對照表」選擇一支腳本。 |
| 3.3、4.2 | 實驗二：加入 SMOTE、Cluster Centroids、SMOTEENN | `04_experiment_two_combinations/resampling/`，並重用 `01_`、`02_`、`03_` | 三支 `resample_training_with_*.py` 各處理一種重採樣；沒有涵蓋論文全部 24 種順序組合的單一入口。 |
| 3.4.3.4、3.5、4 | 分類器調參與評估 | `03_modeling_and_evaluation/grid_search/`、`03_modeling_and_evaluation/feature_model_evaluation/` | `tune_random_forest_hyperparameters.py`、`tune_xgboost_hyperparameters.py`、`tune_svm_hyperparameters.py` 及對應的模型評估腳本。 |

論文實驗一的 43 種策略包含 Baseline 1 種、單一 FS 3 種、單一 IS 3 種、FS 平行集成 9 種、IS 平行集成 9 種，以及兩個方向的序列式方法各 9 種。上表是**論文方法與現有程式的對照**；並不表示每支腳本下載後即可直接執行。

### 實驗一：單一方法與平行集成

單一方法的六支腳本位於 `01_base_selection_methods/`。先執行 CART、MI、GA 特徵選取及 CNN、ENN、GA 樣本選取，集成腳本才有可讀取的前一階段輸出。各集成方法包含兩兩聯集、兩兩交集、三者聯集、三者交集與「多重交集」，合計各 9 種。**多重交集**在程式中表示至少被三種基礎方法中的兩種選中，與嚴格三者交集不同。

| 特徵集成步驟 | 程式 | 主要作用 |
| --- | --- | --- |
| 彙整 CART／MI／GA | `02_experiment_one_combinations/ensemble_methods/collect_three_feature_selection_results.py` | 讀取三種 FS 摘要，產生 `Combined_FS.csv`。 |
| 建立九種特徵子集 | `02_experiment_one_combinations/ensemble_methods/build_feature_ensemble_subsets.py` | 讀取 `Combined_FS.csv`，產生特徵集合與精簡率摘要。 |
| 產生五折集成資料 | `02_experiment_one_combinations/ensemble_methods/prepare_nine_feature_ensemble_datasets.py` | 按特徵子集輸出對應的訓練／測試折檔。 |
| 分類評估 | `02_experiment_one_combinations/ensemble_methods/evaluate_nine_feature_ensembles.py` | XGBoost 集成評估範例；`feature_sets` 在原檔為空清單，需先填入特徵索引。RF、SVM 評估使用 `03_modeling_and_evaluation/` 的相應程式。 |

| 樣本集成步驟 | 程式 | 主要作用 |
| --- | --- | --- |
| 彙整 CNN／ENN／GA | `02_experiment_one_combinations/ensemble_methods/collect_three_instance_selection_results.py` | 讀取三種 IS 的 `consensus_ids.csv`，產生 `Combined_IS.csv`。 |
| 建立九種樣本子集 | `02_experiment_one_combinations/ensemble_methods/build_instance_ensemble_subsets_from_ids.py` | 依三組 ID 建立集合；原檔的 `IS_ENN`、`IS_CNN`、`IS_GA` 是空清單，須先填入。 |
| 輸出格式轉換 | `02_experiment_one_combinations/ensemble_methods/build_instance_ensemble_subsets_from_outputs.py` | 將既有集成子集表轉成按方法分欄的 ID 檔；原檔的 `fold_paths` 為空，屬選用步驟。 |
| 產生五折集成資料 | `02_experiment_one_combinations/ensemble_methods/prepare_nine_instance_ensemble_datasets.py` | 依共識 ID 篩選訓練折，保留測試折。 |
| 分類評估 | `02_experiment_one_combinations/ensemble_methods/evaluate_nine_instance_ensembles.py` | XGBoost 評估範例；原檔的集合 ID 清單為空，且需確認 `base_path` 等設定。RF、SVM 評估使用 `03_modeling_and_evaluation/` 的相應程式。 |

`build_feature_ensemble_subsets_template.py` 是需手動填入 `org_features` 與特徵集合的範本；原檔尚未填值，**不是可直接執行的入口**。

### 實驗一：FS → IS 對照表（論文 3.2.6）

下表所有檔案均位於 `02_experiment_one_combinations/feature_then_instance_selection/`。第一階段使用對應 FS 腳本產生的折檔，再選擇以下第二階段腳本；每個檔案對應論文中的一種序列組合。

| 第一階段 FS | 第二階段 CNN | 第二階段 ENN | 第二階段 GA |
| --- | --- | --- | --- |
| CART | `cart_features_then_cnn_instances.py` | `cart_features_then_enn_instances.py` | `cart_features_then_ga_instances.py` |
| MI | `mi_features_then_cnn_instances.py` | `mi_features_then_enn_instances.py` | `mi_features_then_ga_instances.py` |
| GA | `ga_features_then_cnn_instances.py` | `ga_features_then_enn_instances.py` | `ga_features_then_ga_instances.py` |

### 實驗一：IS → FS 對照表（論文 3.2.7）

下表所有檔案均位於 `02_experiment_one_combinations/instance_then_feature_selection/`。第一階段使用對應 IS 腳本產生的折檔，再選擇以下第二階段腳本。

| 第一階段 IS | 第二階段 CART | 第二階段 MI | 第二階段 GA |
| --- | --- | --- | --- |
| CNN | `cnn_instances_then_cart_features.py` | `cnn_instances_then_mi_features.py` | `cnn_instances_then_ga_features.py` |
| ENN | `enn_instances_then_cart_features.py` | `enn_instances_then_mi_features.py` | `enn_instances_then_ga_features.py` |
| GA | `ga_instances_then_cart_features.py` | `ga_instances_then_mi_features.py` | `ga_instances_then_ga_features.py` |

### 實驗二：重採樣與前處理順序（論文 3.3、4.2）

實驗二從 IR ≥ 2 的 10 個資料集出發。論文比較四類前階段策略（FS、IS、FS → IS、IS → FS）與三種重採樣方法的兩個順序；針對 AUC 與 F1-score 選用的基礎策略可能不同。重採樣入口如下：

| 重採樣方法 | 入口腳本 | 作用 |
| --- | --- | --- |
| SMOTE | `04_experiment_two_combinations/resampling/resample_training_with_smote.py` | 僅對訓練折執行 SMOTE；少數類別樣本不足時跳過。 |
| Cluster Centroids | `04_experiment_two_combinations/resampling/resample_training_with_cluster_centroids.py` | 僅對訓練折執行欠採樣。 |
| SMOTEENN | `04_experiment_two_combinations/resampling/resample_training_with_smote_enn.py` | 僅對訓練折執行混合重採樣。 |

**先選取、後重採樣**：先執行 `01_base_selection_methods/` 或 `02_experiment_one_combinations/` 中對應的方法，將選取後折檔所在目錄填入重採樣腳本的 `fold_paths`，再評估分類器。**先重採樣、後選取**：先對原始訓練折執行上表腳本，再將產生的折檔接入 FS／IS 腳本。由於重採樣輸出會移除 ID，而多數選取腳本將第一欄視為 ID，此順序需要為重採樣後的樣本重新建立唯一 ID，或相應修改選取腳本的欄位讀取邏輯，不能只更改路徑就直接串接。三支重採樣腳本只執行重採樣步驟；論文表 4-9、4-10 的完整組合、跨資料集彙整與 Wilcoxon 檢定沒有專用的自動化入口。

### 分類器入口（論文 3.4.3.4、3.5）

| 目的 | 對應程式 |
| --- | --- |
| RF、SVM 原始資料五折基準 | `03_modeling_and_evaluation/feature_model_evaluation/evaluate_random_forest_cross_validation.py`、`evaluate_svm_cross_validation.py`；另有 `evaluate_standardized_svm_cross_validation.py` 作為標準化 SVM 版本。 |
| 已選特徵的模型評估 | `03_modeling_and_evaluation/feature_model_evaluation/evaluate_selected_features_with_random_forest.py`、`evaluate_selected_features_with_svm.py`、`compare_selected_features_with_xgboost.py`。最後一支包含資料集專屬特徵索引與標籤位置設定，須按實際輸入調整。 |
| RF、SVM、XGBoost 超參數搜尋 | `03_modeling_and_evaluation/grid_search/tune_random_forest_hyperparameters.py`、`tune_svm_hyperparameters.py`、`tune_xgboost_hyperparameters.py`。這些腳本讀取已指定的折檔目錄，並以平均 AUC 選擇參數。 |

## 資料及執行條件

論文採用 20 個來自 UCI Machine Learning Repository 與 Feature Selection @ ASU 的公開資料集；其中 10 個不平衡資料集用於實驗二。**本儲存庫只有程式碼，沒有原始資料、五折切分檔或論文結果表。** 資料集名稱、樣本數、特徵數及 IR 請參閱論文表 3-1。

大部分選取腳本預期每個資料集事先具有五組無標頭 CSV：

```text
<dataset>/output/
  fold_1_train.csv  fold_1_test.csv
  fold_2_train.csv  fold_2_test.csv
  ...
  fold_5_train.csv  fold_5_test.csv
```

原始折檔通常以 `樣本 ID, 特徵 1, …, 特徵 n, 類別標籤` 排列；ID 用於樣本選取與集合運算。部分重採樣輸出移除 ID，改為 `特徵 1, …, 特徵 n, 類別標籤`。基準模型腳本讀取的是單一原始 CSV（特徵在前、標籤在最後），並在內部建立五折；它與已有 ID 的折檔介面不同。串接任何兩支腳本前，須核對前者輸出與後者 `iloc` 欄位切片一致。資料清理及原始五折切分的完整自動流程未收入此目錄。

論文記載的環境為 Windows 11、Python 3.13.9、32 GB RAM。程式直接使用 `numpy`、`pandas`、`scikit-learn`、`imbalanced-learn`、`xgboost` 與 `deap`；可先在隔離的 Python 環境安裝：

```powershell
python -m pip install numpy pandas scikit-learn imbalanced-learn xgboost deap
```

開始執行前，請逐一修改目標腳本中的 `fold_path`、`fold_paths`、`fold_dir`、輸出目錄及資料集專屬參數。若同一變數出現多次，Python 以最後一次賦值為準。部分原檔僅保留 `fold_path1` 等歷史路徑，卻直接使用 `fold_path`；例如 `select_features_with_mutual_information.py` 和 `collect_three_feature_selection_results.py`，需先補上當次有效路徑。程式沒有版本鎖定檔，也沒有可一鍵重建論文全部表圖的流程。若用此程式對新資料進行獨立評估，應將特徵／樣本選取、調參與重採樣限制在訓練資料中，並重新檢查跨折共識集合的建立方式。

路徑與資料備妥後，單支腳本可由儲存庫根目錄啟動，例如：

```powershell
python .\01_base_selection_methods\feature_selection\select_features_with_cart.py
```

## 論文與引用

林鈺惠（2026）。《多策略資料前處理之研究：結合特徵選取、樣本選取與重採樣方法》。國立中央大學資訊管理學系碩士論文。

```bibtex
@mastersthesis{lin2026multistrategy,
  author = {林鈺惠},
  title  = {多策略資料前處理之研究：結合特徵選取、樣本選取與重採樣方法},
  school = {國立中央大學資訊管理學系},
  year   = {2026},
  type   = {碩士論文}
}
```
