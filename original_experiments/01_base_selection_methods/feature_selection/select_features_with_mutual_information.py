import os
import pandas as pd
import numpy as np
from math import ceil
from collections import Counter
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score

# ===== 可調參數：每折保留 MI 前 80% =====
TOP_PCT = 0.8  # 0~1 之間，例如 0.8 代表前 80%

# ===== 資料夾路徑 =====
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\6_Covertype\output"

fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\1_lung_discrete\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\3_Musk (Version 1)\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\6_urban_land_cover\output"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features\output"
fold_path8 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon\output"
fold_path9 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\9_Dota2 Games Results\output"

fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\3_AR10P\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\5_Yale\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity\output"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171\output"


fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\2_orlraws10P\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output"

# ===== 取得 train/test 檔案 =====
train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

# ===== 特徵頻率統計準備階段（每折取 MI 前 TOP_PCT；略過第 0 欄 ID）=====
feature_counts = Counter()
original_feature_count = None  # 不含 ID

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)

    # 特徵欄位：跳過第 0 欄（ID），最後一欄是標籤
    feature_cols = list(range(1, train_df.shape[1] - 1))
    X_train_full = train_df.iloc[:, feature_cols]
    y_train = train_df.iloc[:, -1]

    if original_feature_count is None:
        original_feature_count = len(feature_cols)

    # mutual_info_classif 對「相對索引」計算
    mi_scores = mutual_info_classif(
        X_train_full, y_train, discrete_features=False, random_state=42
    )

    # 依 MI 分數排序，取前 TOP_PCT
    k = max(1, ceil(TOP_PCT * len(mi_scores)))  # 至少取 1 個
    top_rel_idx = np.argsort(mi_scores)[::-1][:k]  # 由大到小取前 k 個（相對索引）
    selected_absolute = [feature_cols[idx] for idx in top_rel_idx]  # 轉回原始欄位索引

    feature_counts.update(selected_absolute)

# ===== 特徵頻率與平均 =====
total_folds = 5
feature_freq_df = pd.DataFrame(
    {
        "Feature_Index": list(feature_counts.keys()),  # 原始欄位索引（>=1，不含 ID）
        "Count": list(feature_counts.values()),
    }
)
feature_freq_df["Frequency"] = feature_freq_df["Count"] / total_folds

mean_freq = feature_freq_df["Frequency"].mean()
above_avg_features = feature_freq_df[feature_freq_df["Frequency"] >= mean_freq]
# 「原始欄位索引」清單（不含 ID）
above_avg_list = sorted(above_avg_features["Feature_Index"].tolist())

print("\n=== 高頻特徵篩選（略過 ID）===")
print(f"🔢 出現頻率的平均值：{mean_freq:.2f}")
print(f"✅ 高於平均頻率的特徵數量：{len(above_avg_list)}")
print(f"📉 原始特徵數（不含 ID）：{original_feature_count}")
reduction_rate = 1 - len(above_avg_list) / original_feature_count
print(f"📈 特徵精簡率：{reduction_rate:.4f}")

# ===== 使用高頻特徵重新訓練 XGBoost =====
model = XGBClassifier(eval_metric="logloss", random_state=42)
results_fixed_features = []

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    # 用「原始欄位索引」（不含 ID）
    X_train = train_df.iloc[:, above_avg_list].to_numpy()
    y_train = train_df.iloc[:, -1]
    X_test = test_df.iloc[:, above_avg_list].to_numpy()
    y_test = test_df.iloc[:, -1]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    if len(np.unique(y_test)) == 2:
        auc = roc_auc_score(y_test, y_prob[:, 1])
    else:
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")

    results_fixed_features.append(
        {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, average="weighted", zero_division=0
            ),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "AUC": auc,
            "G-means": geometric_mean_score(y_test, y_pred, average="weighted"),
        }
    )

# ===== 五折平均評估指標 =====
avg_result = pd.DataFrame(results_fixed_features).mean().to_dict()

# ===== 加入特徵統計資訊 =====
avg_result["Mean_Frequency"] = round(mean_freq, 4)
avg_result["Selected_Features"] = len(above_avg_list)  # 不含 ID
avg_result["Original_Features"] = original_feature_count  # 不含 ID
avg_result["Reduction_Rate"] = round(reduction_rate, 4)
avg_result["Selected_Feature_Indices"] = str(above_avg_list)  # 原始欄位索引（>=1）
avg_result["TOP_PCT"] = TOP_PCT

# ===== 顯示結果 =====
print("\n=== 高頻特徵固定後的五折平均結果 ===")
for k, v in avg_result.items():
    print(f"{k:<25}: {v:.6f}" if isinstance(v, float) else f"{k:<25}: {v}")

# ===== 建立 MI_output 資料夾 =====
mi_output_dir = os.path.join(fold_path, "FS_MI_output_80")
os.makedirs(mi_output_dir, exist_ok=True)

# ===== 儲存主輸出 CSV（模型表現 + 特徵資訊）=====
avg_result_df = pd.DataFrame([avg_result])
output_path = os.path.join(mi_output_dir, "MI_xgb_output_80.csv")
avg_result_df.to_csv(output_path, index=False)
print(f"\n✅ 模型結果已儲存至：{output_path}")

# ===== 儲存精簡後的 train/test 檔案到 MI_output 資料夾 =====
# 規則：保留 ID（第 0 欄）＋ 選中之特徵欄位（不含 ID）＋ label（最後一欄）
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    keep_cols = [0] + above_avg_list + [-1]
    reduced_train = train_df.iloc[:, keep_cols]
    reduced_test = test_df.iloc[:, keep_cols]

    train_out_path = os.path.join(mi_output_dir, f"fold_{i+1}_train.csv")
    test_out_path = os.path.join(mi_output_dir, f"fold_{i+1}_test.csv")

    reduced_train.to_csv(train_out_path, index=False, header=False)
    reduced_test.to_csv(test_out_path, index=False, header=False)

    print(f"✅ 已儲存：{train_out_path}")
    print(f"✅ 已儲存：{test_out_path}")
