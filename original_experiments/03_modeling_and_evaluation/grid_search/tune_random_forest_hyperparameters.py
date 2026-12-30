import os
import pandas as pd
import numpy as np
from itertools import product
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score

# ===== 路徑設定 =====
# (10)
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity"
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking"

# (100)
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon"

# (1000)
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity"
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171"

# (10000)
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene"


fold_dir = os.path.join(
    fold_path,
    "output",
    "FS_Ensembling_data",
    "FS_CART MI GA 多重交集",
    "FS多重交集_GA_output",
)
output_dir = os.path.join(
    fold_path,
    "output",
    "FS_Ensembling_data",
    "FS_CART MI GA 多重交集",
    "FS多重交集_GA_output",
)
os.makedirs(output_dir, exist_ok=True)

# 取得 train/test 檔案名稱
train_files = sorted([f for f in os.listdir(fold_dir) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_dir) if "test" in f])

# ===== Grid Search 超參數設定 =====
param_grid = {
    "n_estimators": [100, 150, 200],  # Number of trees
}

# 建立所有排列組合
param_combinations = list(product(param_grid["n_estimators"]))

# 儲存最佳結果
best_auc = -1
best_result = None
best_params = None

# ===== 開始 Grid Search =====
for (n_estimators,) in param_combinations:
    accs, precs, recalls, aucs, f1s, gms = [], [], [], [], [], []

    for i in range(5):  # 5 folds
        train_df = pd.read_csv(os.path.join(fold_dir, train_files[i]), header=None)
        test_df = pd.read_csv(os.path.join(fold_dir, test_files[i]), header=None)

        # 特徵與標籤(跳過第0欄)
        X_train = train_df.iloc[:, 1:-1].to_numpy()
        y_train = train_df.iloc[:, -1].to_numpy()
        X_test = test_df.iloc[:, 1:-1].to_numpy()
        y_test = test_df.iloc[:, -1].to_numpy()

        # 特徵與標籤(從第0欄)
        # X_train = train_df.iloc[:, :-1].to_numpy()
        # y_train = train_df.iloc[:, -1].to_numpy()
        # X_test = test_df.iloc[:, :-1].to_numpy()
        # y_test = test_df.iloc[:, -1].to_numpy()

        # 建立模型
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42,
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        # AUC（二元/多元處理）
        if len(np.unique(y_test)) == 2:
            auc = roc_auc_score(y_test, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")

        accs.append(accuracy_score(y_test, y_pred))
        precs.append(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        )
        recalls.append(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        )
        f1s.append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        aucs.append(auc)
        gms.append(geometric_mean_score(y_test, y_pred, average="weighted"))

    # 平均結果
    mean_results = {
        "Model": "RandomForest_GridSearch",
        "Accuracy": np.mean(accs),
        "Precision": np.mean(precs),
        "Recall": np.mean(recalls),
        "AUC": np.mean(aucs),
        "F1-score": np.mean(f1s),
        "G-means": np.mean(gms),
        "n_estimators": n_estimators,
    }

    # 更新最佳
    if mean_results["AUC"] > best_auc:
        best_auc = mean_results["AUC"]
        best_result = mean_results
        best_params = (n_estimators,)

# ===== 輸出最佳結果到 CSV =====
results_df = pd.DataFrame([best_result])
print(results_df)

output_path = os.path.join(output_dir, "RF_FeatureSelection多重交集_GA_output.csv")
results_df.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"\n✅ 最佳結果已儲存至：{output_path}")
