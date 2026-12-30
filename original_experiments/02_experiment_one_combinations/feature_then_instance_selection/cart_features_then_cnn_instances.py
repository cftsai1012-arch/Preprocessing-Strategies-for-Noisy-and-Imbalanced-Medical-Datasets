import os
import pandas as pd
import numpy as np
from collections import Counter
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score
from imblearn.under_sampling import CondensedNearestNeighbour
from sklearn.preprocessing import LabelEncoder

# ===== 資料夾路徑 =====
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output\FS_CART_output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement\output\FS_CART_output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients\output\FS_CART_output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output\FS_CART_output"
# fold_path5、6跑太久
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output\FS_CART_output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\6_Covertype\output\FS_CART_output"

fold_path1 = r""
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin\output\FS_CART_output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\3_Musk (Version 1)\output\FS_CART_output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction\output\FS_CART_output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output\FS_CART_output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\6_urban_land_cover\output\FS_CART_output"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features\output\FS_CART_output"
fold_path8 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon\output\FS_CART_output"
# fold_path9跑太久
fold_path9 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\9_Dota2 Games Results\output\FS_CART_output"

fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon\output\FS_CART_output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA\output\FS_CART_output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\3_AR10P\output\FS_CART_output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL\output\FS_CART_output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\5_Yale\output\FS_CART_output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity\output\FS_CART_output"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171\output\FS_CART_output"


fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85\output\FS_CART_output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\2_orlraws10P\output\FS_CART_output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output\FS_CART_output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output\FS_CART_output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output\FS_CART_output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output\FS_CART_output"


cnn_output_path = os.path.join(fold_path, "CART_CNN_output")
os.makedirs(cnn_output_path, exist_ok=True)

# ===== 檔案清單 =====
train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

results = []
fold_counts = []
all_retained_ids = []

# ===== 第一次：執行 CNN，記錄每筆樣本是否被保留（根據 ID）=====
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    ids = train_df.iloc[:, 0].to_numpy()
    X_train = train_df.iloc[:, 1:-1].to_numpy()
    y_train = train_df.iloc[:, -1].to_numpy()

    cnn = CondensedNearestNeighbour(n_neighbors=1, n_seeds_S=1, random_state=42)
    X_sel, y_sel = cnn.fit_resample(X_train, y_train)

    # 找出被保留的樣本在原始資料中的 ID
    retained_mask = (
        pd.DataFrame(X_train)
        .apply(tuple, axis=1)
        .isin(pd.DataFrame(X_sel).apply(tuple, axis=1))
    )
    retained_ids = ids[retained_mask.values]
    all_retained_ids.extend(retained_ids)

# ===== 平均次數法：計算每個 ID 被保留的次數，選出高於平均的共識樣本 =====
id_counter = Counter(all_retained_ids)
avg_count = sum(id_counter.values()) / len(id_counter)
consensus_ids = {id_ for id_, count in id_counter.items() if count > avg_count}

all_classes = set()
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    y_all = train_df.iloc[:, -1].to_numpy()
    all_classes.update(np.unique(y_all))
all_classes = sorted(all_classes)

print(f"📌 全部應有類別: {[int(x) for x in all_classes]}")

# 第二次：以共識 ID 過濾訓練資料，重新訓練與測試
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    train_df_filtered = train_df[train_df.iloc[:, 0].isin(consensus_ids)]
    X_sel = train_df_filtered.iloc[:, 1:-1].to_numpy()
    y_sel = train_df_filtered.iloc[:, -1].to_numpy()
    X_test = test_df.iloc[:, 1:-1].to_numpy()
    y_test = test_df.iloc[:, -1].to_numpy()

    current_classes = np.unique(y_sel)
    all_classes_set = set(int(x) for x in all_classes)
    y_sel_set = set(int(x) for x in np.unique(y_sel))
    missing_classes = sorted(all_classes_set - y_sel_set)
    if missing_classes:
        print(f"⚠️ Fold {i+1} 缺少類別：{sorted(missing_classes)}，已跳過該折。")
        continue

    print(f"✅ Fold {i+1} 保留的類別: {current_classes}")

    n_orig = len(train_df)
    n_sel = len(train_df_filtered)
    fold_counts.append(f"{n_orig}:{n_sel}")

    # 儲存精簡後資料
    train_df_filtered.to_csv(
        os.path.join(cnn_output_path, f"fold_{i+1}_train_CNN.csv"),
        index=False,
        header=False,
    )

    try:
        le = LabelEncoder()
        y_sel_enc = le.fit_transform(y_sel)

        model = XGBClassifier(
            eval_metric="logloss",
            random_state=42,
        )
        model.fit(X_sel, y_sel_enc)

        y_pred_enc = model.predict(X_test)
        y_pred = le.inverse_transform(y_pred_enc)
        y_prob = model.predict_proba(X_test)

        auc = (
            roc_auc_score(y_test, y_prob[:, 1])
            if len(np.unique(y_test)) == 2
            else roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
        )

        results.append(
            {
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

    except Exception as e:
        print(f"❌ Fold {i+1} 發生錯誤，已跳過該折。\n錯誤訊息：{e}")
        continue

# ===== 輸出平均指標與精簡率資訊（包含共識 ID 清單） =====
reduction_rates = []
for entry in fold_counts:
    total, kept = map(int, entry.split(":"))
    reduction = 1 - (kept / total)
    reduction_rates.append(round(reduction, 4))
avg_reduction = round(sum(reduction_rates) / len(reduction_rates), 4)

avg_result = pd.DataFrame(results).mean()
summary_dict = avg_result.to_dict()
summary_dict["Fold_Counts"] = str(fold_counts)
summary_dict["Reduction_Rates_PerFold"] = str(reduction_rates)
summary_dict["Average_Reduction_Rate"] = avg_reduction

# 新增共識 ID 數量與具體內容
summary_dict["Consensus_ID_Count"] = len(consensus_ids)
summary_dict["Consensus_IDs"] = ",".join(map(str, sorted(consensus_ids)))

# 輸出成 CSV
summary_df = pd.DataFrame([summary_dict])
output_path = os.path.join(cnn_output_path, "CART_CNN_xgb_output.csv")
summary_df.to_csv(output_path, index=False)

print(f"✅ 已完成：共識樣本數 = {len(consensus_ids)}，結果儲存於：{output_path}")

# 共識 ID 另存為單獨檔案（可選）
pd.DataFrame(sorted(consensus_ids), columns=["Consensus_ID"]).to_csv(
    os.path.join(cnn_output_path, "consensus_ids.csv"), index=False
)
