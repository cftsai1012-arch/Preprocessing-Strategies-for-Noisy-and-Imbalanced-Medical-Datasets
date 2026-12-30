import os
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from imblearn.metrics import geometric_mean_score

# ===== 資料夾路徑 =====
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output"

train_files = [f"fold_{i+1}_train.csv" for i in range(5)]
test_files = [f"fold_{i+1}_test.csv" for i in range(5)]

# ===== 多組 ID 陣列（請填入你從圖片中擷取的內容）=====
enn_cnn_ids = []  # ENN ∪ CNN
enn_ga_ids = []  # ENN ∪ GA
cnn_ga_ids = []  # CNN ∪ GA
enn_cnn_ga_ids = []  # ENN ∪ CNN ∪ GA

enn_and_cnn_ids = []  # ENN ∩ CNN
enn_and_ga_ids = []  # ENN ∩ GA
cnn_and_ga_ids = []  # CNN ∩ GA
enn_cnn_ga_common = []  # ENN ∩ CNN ∩ GA

enn_cnn_ga_all = []  # ENN CNN GA 多重交集（若與 ∪ CNN GA 一樣也可以共用）

# ===== 統一放入字典（依名稱對應）=====
all_sets = {
    "ENN_∪_CNN": enn_cnn_ids,
    "ENN_∪_GA": enn_ga_ids,
    "CNN_∪_GA": cnn_ga_ids,
    "ENN_∪_CNN_∪_GA": enn_cnn_ga_ids,
    "ENN_∩_CNN": enn_and_cnn_ids,
    "ENN_∩_GA": enn_and_ga_ids,
    "CNN_∩_GA": cnn_and_ga_ids,
    "ENN_∩_CNN_∩_GA": enn_cnn_ga_common,
    "ENN_CNN_GA_多重交集": enn_cnn_ga_all,
}


# ===== 評估函數：XGBoost 訓練每組樣本 =====
def evaluate_by_ids(id_list, set_name):
    results = []
    for i in range(5):
        train_df = pd.read_csv(os.path.join(base_path, train_files[i]), header=None)
        test_df = pd.read_csv(os.path.join(base_path, test_files[i]), header=None)

        # 篩選訓練資料
        train_filtered = train_df[train_df.iloc[:, 0].isin(id_list)]
        if train_filtered.empty:
            print(f"⚠️ {set_name} Fold {i+1} 無資料，跳過")
            continue

        X_train = train_filtered.iloc[:, 1:-1].to_numpy()
        y_train = train_filtered.iloc[:, -1].to_numpy()
        X_test = test_df.iloc[:, 1:-1].to_numpy()
        y_test = test_df.iloc[:, -1].to_numpy()

        try:
            model = XGBClassifier(eval_metric="logloss", random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)

            auc = (
                roc_auc_score(y_test, y_prob[:, 1])
                if len(np.unique(y_test)) == 2
                else roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="weighted"
                )
            )

            results.append(
                {
                    "Fold": i + 1,
                    "Accuracy": accuracy_score(y_test, y_pred),
                    "Precision": precision_score(
                        y_test, y_pred, average="weighted", zero_division=0
                    ),
                    "Recall": recall_score(
                        y_test, y_pred, average="weighted", zero_division=0
                    ),
                    "F1-score": f1_score(
                        y_test, y_pred, average="weighted", zero_division=0
                    ),
                    "AUC": auc,
                    "G-means": geometric_mean_score(y_test, y_pred, average="weighted"),
                }
            )
        except ValueError as e:
            print(f"❌ {set_name} Fold {i+1} 發生錯誤：{e}")
            continue

    if not results:
        print(f"⚠️ {set_name} 全部 Fold 皆失敗，無結果")
        return pd.DataFrame()  # 回傳空 DataFrame

    df = pd.DataFrame(results)
    df.loc["Average"] = df.mean(numeric_only=True)
    return df


# === 建立總結果列表 ===
summary_results = []

# ===== 執行所有組合（僅取平均結果）=====
for name, ids in all_sets.items():
    print(f"\n📊 評估中：{name}")
    df_result = evaluate_by_ids(ids, name)

    # ➤ 取平均結果那一列
    avg_row = df_result[df_result.index == "Average"].copy()
    avg_row.insert(0, "Method", name)
    summary_results.append(avg_row)

# === 合併所有平均結果 ===
df_summary = pd.concat(summary_results, ignore_index=True)
df_summary = df_summary.drop(columns=["Fold"])
# === 輸出為一個總結 CSV 檔案 ===
summary_output_path = os.path.join(base_path, "IS_Ensembling", "IS_XGB_9summary.csv")
os.makedirs(os.path.dirname(summary_output_path), exist_ok=True)
df_summary.to_csv(summary_output_path, index=False, encoding="utf-8-sig")
print(f"\n✅ 所有平均結果已儲存至：{summary_output_path}")
