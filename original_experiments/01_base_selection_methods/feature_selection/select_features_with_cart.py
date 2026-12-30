import os
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectFromModel
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score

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

output_dir = os.path.join(fold_path, "FS_CART_output")
os.makedirs(output_dir, exist_ok=True)

# ===== 取得 train/test 檔案 =====
train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

# ===== 特徵頻率統計：每折 CART 選特徵（略過第 0 欄 ID）=====
feature_counts = Counter()
original_feature_count = None
selected_cols_global = None  # 之後會存放「對應到原始資料」的特徵欄位索引

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    # 特徵欄位：跳過第 0 欄（ID），最後一欄是標籤
    feature_cols = list(range(1, train_df.shape[1] - 1))
    X_train = train_df.iloc[:, feature_cols]
    y_train = train_df.iloc[:, -1]

    if original_feature_count is None:
        original_feature_count = len(feature_cols)

    cart = DecisionTreeClassifier(random_state=42)
    cart.fit(X_train, y_train)
    selector = SelectFromModel(cart, prefit=True)
    # 這些是相對於 X_train（已跳過 ID）的小索引
    selected_relative = np.where(selector.get_support())[0].tolist()
    # 轉回原始欄位索引（+1 偏移）
    selected_absolute = [feature_cols[idx] for idx in selected_relative]

    feature_counts.update(selected_absolute)

# ===== 計算特徵頻率 =====
total_folds = 5
feature_freq_df = pd.DataFrame(
    {
        "Feature_Index": list(feature_counts.keys()),  # 這裡是原始欄位索引（已排除 ID）
        "Count": list(feature_counts.values()),
    }
)
feature_freq_df["Frequency"] = feature_freq_df["Count"] / total_folds

mean_freq = feature_freq_df["Frequency"].mean()
print(f"\n🔢 出現頻率的平均值：{mean_freq:.2f}")

above_avg_features = feature_freq_df[feature_freq_df["Frequency"] >= mean_freq]
# 注意：這裡的索引已是「原始欄位索引」，不包含 0（ID）
above_avg_list = sorted(above_avg_features["Feature_Index"].tolist())
print(f"✅ 高於平均頻率的特徵數量：{len(above_avg_list)}")

# ===== 計算特徵精簡率（以不含 ID 的特徵總數為分母）=====
reduction_rate = 1 - len(above_avg_list) / original_feature_count
print(f"📉 原始特徵數（不含 ID）：" + str(original_feature_count))
print(f"📈 特徵精簡率：{reduction_rate:.4f}")

# ===== 使用高頻特徵重新訓練 XGBoost 並五折平均 =====
model = XGBClassifier(eval_metric="logloss", random_state=42)
results_fixed_features = []

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    # 直接以「原始欄位索引」擷取特徵（不包含 ID）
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

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    gm = geometric_mean_score(y_test, y_pred, average="weighted")

    results_fixed_features.append(
        {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": recall,
            "F1-score": f1,
            "AUC": auc,
            "G-means": gm,
        }
    )

# ===== 平均結果與輸出 =====
avg_result = pd.DataFrame(results_fixed_features).mean().to_dict()

print("\n=== 高頻特徵固定後的五折平均結果 ===")
for k, v in avg_result.items():
    print(f"{k:<10}: {v:.6f}")

# 加入附加資訊
avg_result["Original_Features"] = original_feature_count  # 不含 ID
avg_result["Selected_Features"] = len(above_avg_list)  # 不含 ID
avg_result["Reduction_Rate"] = reduction_rate
avg_result["Selected_Feature_Indices"] = str(above_avg_list)  # 原始欄位索引（>=1）

# 輸出 CSV
avg_result_df = pd.DataFrame([avg_result])
output_path = os.path.join(output_dir, "CART_xgb_output.csv")
avg_result_df.to_csv(output_path, index=False)
print(f"\n✅ 五折平均結果已儲存至：{output_path}")

# ===== 儲存精簡後的 train/test 資料檔到 CART_output / IM_output 資料夾 =====
# 規則：保留 ID（第 0 欄）＋ 選中之特徵欄位（不含 ID）＋ label（最後一欄）
for i in range(1, 6):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i - 1]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i - 1]), header=None)

    keep_cols = [0] + above_avg_list + [-1]  # 保留 ID 與標籤
    reduced_train = train_df.iloc[:, keep_cols]
    reduced_test = test_df.iloc[:, keep_cols]

    train_out_path = os.path.join(output_dir, f"fold_{i}_train.csv")
    test_out_path = os.path.join(output_dir, f"fold_{i}_test.csv")

    reduced_train.to_csv(train_out_path, index=False, header=False)
    reduced_test.to_csv(test_out_path, index=False, header=False)

    print(f"✅ fold {i}: train -> {train_out_path}, test -> {test_out_path}")

print(f"\n🎉 每折精簡後的 train/test 檔案已成功儲存至：{output_dir}")
