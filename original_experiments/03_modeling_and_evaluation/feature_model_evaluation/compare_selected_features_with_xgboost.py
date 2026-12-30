import os
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score

# 資料夾與特徵設定
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\論文研究主題\候選資料集\FS數10000資料集\GLA_BRA_180\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\論文研究主題\候選資料集\FS數10000資料集\SMK_CAN_187\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\論文研究主題\候選資料集\FS數10000資料集\1_GLI_85\output_"
selected_features = [3454, 18559]

# 取得 train/test 檔案
train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

# 儲存結果表格
results = {
    "Model": [],
    "Accuracy": [],
    "Precision": [],
    "Recall": [],
    "AUC": [],
    "F1-score": [],
    "G-means": [],
}

# 模型初始化
model = XGBClassifier(eval_metric="logloss", random_state=42)

# ---------------------------
# 模型 1：特徵選取後的版本
# ---------------------------
accs, precs, recalls, aucs, f1s, gms = [], [], [], [], [], []

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    # Label 為第 0 欄，需轉換為 0,1,2
    y_train = train_df.iloc[:, 0] - 1
    y_test = test_df.iloc[:, 0] - 1

    # 特徵欄為第 1 欄開始，需對應特徵索引
    X_train = train_df.iloc[:, 1:].iloc[:, selected_features].to_numpy()
    X_test = test_df.iloc[:, 1:].iloc[:, selected_features].to_numpy()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    if len(np.unique(y_test)) == 2:
        auc = roc_auc_score(y_test, y_prob[:, 1])
    else:
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")

    accs.append(accuracy_score(y_test, y_pred))
    precs.append(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recalls.append(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1s.append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    aucs.append(auc)
    gms.append(geometric_mean_score(y_test, y_pred, average="weighted"))

results["Model"].append("XGBoost_SelectedFeatures")
results["Accuracy"].append(np.mean(accs))
results["Precision"].append(np.mean(precs))
results["Recall"].append(np.mean(recalls))
results["AUC"].append(np.mean(aucs))
results["F1-score"].append(np.mean(f1s))
results["G-means"].append(np.mean(gms))

# ---------------------------
# 模型 2：未特徵選取（使用所有特徵）
# ---------------------------
accs, precs, recalls, aucs, f1s, gms = [], [], [], [], [], []

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    y_train = train_df.iloc[:, 0] - 1
    y_test = test_df.iloc[:, 0] - 1

    all_feature_indices = list(range(1, train_df.shape[1]))  # 避開第 0 欄 (label)
    X_train = train_df.iloc[:, all_feature_indices].to_numpy()
    X_test = test_df.iloc[:, all_feature_indices].to_numpy()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    if len(np.unique(y_test)) == 2:
        auc = roc_auc_score(y_test, y_prob[:, 1])
    else:
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")

    accs.append(accuracy_score(y_test, y_pred))
    precs.append(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recalls.append(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1s.append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    aucs.append(auc)
    gms.append(geometric_mean_score(y_test, y_pred, average="weighted"))

results["Model"].append("XGBoost_AllFeatures")
results["Accuracy"].append(np.mean(accs))
results["Precision"].append(np.mean(precs))
results["Recall"].append(np.mean(recalls))
results["AUC"].append(np.mean(aucs))
results["F1-score"].append(np.mean(f1s))
results["G-means"].append(np.mean(gms))

# 顯示結果
results_df = pd.DataFrame(results)
print(results_df)

# 輸出結果至 CSV
output_path = os.path.join(fold_path, "XGBoost_Selected_vs_AllFeatures_Results.csv")
results_df.to_csv(output_path, index=False)
print(f"\n✅ 結果已儲存至：{output_path}")
