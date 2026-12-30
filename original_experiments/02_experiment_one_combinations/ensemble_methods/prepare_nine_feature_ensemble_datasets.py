import os
import pandas as pd

# === 六個資料夾 (可放多個) ===
fold_paths = [
    r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85\output",
    r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output",
    r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output",
    r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output",
    r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output",
]

# === 資料夾路徑 ===
# (10)
# fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output"
# fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement\output"
# fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients\output"
# fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output"
# fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output"

# # (100)
# fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin\output"
# fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction\output"
# fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output"
# fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features\output"
# fold_path8 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon\output"

# # (1000)
# fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon\output"
# fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA\output"
# fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL\output"
# fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity\output"
# fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171\output"

# # (10000)
# r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85\output",
# r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output",
# r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output",
# r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output",
# r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output"

# === 對應 FS 子集 → 目標資料夾名稱 ===
fs_folder_map = {
    "FS1": "FS_CART ∪ MI",
    "FS2": "FS_CART ∪ GA",
    "FS3": "FS_MI ∪ GA",
    "FS4": "FS_CART ∪ MI ∪ GA",
    "FS5": "FS_CART ∩ MI",
    "FS6": "FS_CART ∩ GA",
    "FS7": "FS_GA ∩ MI",
    "FS8": "FS_CART ∩ MI ∩ GA",
    "FS9": "FS_CART MI GA 多重交集",
}

# === 主程式 ===
for fold_path in fold_paths:
    print(f"\n📁 處理資料夾：{fold_path}")

    subset_file = os.path.join(
        fold_path, "FS_Ensembling", "FS_EnsemblingMethods_subsets.csv"
    )
    if not os.path.exists(subset_file):
        print(f"⚠️ 找不到 {subset_file}，略過此資料夾")
        continue

    df_subsets = pd.read_csv(subset_file)

    # 這裡沿用你原本的邏輯：取第 3~11 欄(共9欄) 作為 9 組子集
    target_cols = df_subsets.columns[3:12]

    # 抓出 9 組特徵子集
    feature_sets = {}
    for idx, col in enumerate(target_cols, start=1):
        features = df_subsets[col].dropna().astype(int).tolist()
        feature_sets[f"FS{idx}"] = features

    # === 新增最外層資料夾 ===
    fs_base_dir = os.path.join(fold_path, "FS_Ensembling_data")
    os.makedirs(fs_base_dir, exist_ok=True)

    # 處理每個子集
    for fs_name, features in feature_sets.items():
        target_folder = fs_folder_map.get(fs_name, "FS_Unknown")

        # 所有子資料夾放在 FS_Ensembling_data 裡
        output_dir = os.path.join(fs_base_dir, target_folder)
        os.makedirs(output_dir, exist_ok=True)

        print(
            f"\n➡️ {fs_name}: 儲存到「{target_folder}」資料夾中 ({len(features)} 個特徵)；並保留第0欄ID + 最後一欄Label"
        )

        for fold in range(1, 6):
            # 路徑
            train_path = os.path.join(fold_path, f"fold_{fold}_train.csv")
            test_path = os.path.join(fold_path, f"fold_{fold}_test.csv")

            if not os.path.exists(train_path) or not os.path.exists(test_path):
                print(f"⚠️ fold_{fold} 缺少 train/test 檔案，略過")
                continue

            # 讀取
            train_df = pd.read_csv(train_path, header=None)
            test_df = pd.read_csv(test_path, header=None)

            # ✅ 保留 ID(第0欄) + 子集特徵 + Label(最後一欄)
            cols = [0] + features + [-1]

            train_fs = train_df.iloc[:, cols]
            test_fs = test_df.iloc[:, cols]

            # 輸出
            train_out = os.path.join(output_dir, f"fold_{fold}_train_{fs_name}.csv")
            test_out = os.path.join(output_dir, f"fold_{fold}_test_{fs_name}.csv")

            train_fs.to_csv(train_out, header=False, index=False)
            test_fs.to_csv(test_out, header=False, index=False)

            print(f"✅ 已輸出 fold_{fold}_train/test_{fs_name}.csv")

print("\n🎯 所有資料夾與特徵子集檔案皆已生成完成！（已保留第0欄ID）")
