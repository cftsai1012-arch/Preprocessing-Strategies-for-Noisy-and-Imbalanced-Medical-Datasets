import os
import pandas as pd
import ast

# === 資料夾路徑 ===
# (10)
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output"

fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\6_Covertype\output"

# (100)
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\3_Musk (Version 1)\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\6_urban_land_cover\output"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features\output"
fold_path8 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon\output"
fold_path9 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\9_Dota2 Games Results\output"
# (1000)
fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon\output"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA\output"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\3_AR10P\output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\5_Yale\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity\output"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171\output"


# === 三個檔案路徑 ===
cart_file = os.path.join(fold_path, "FS_CART_output", "CART_xgb_output.csv")
ga_file = os.path.join(fold_path, "FS_GA_output", "GA_XGB_output.csv")
mi_file = os.path.join(fold_path, "FS_MI_output_80", "MI_xgb_output_80.csv")

# === 讀取三個檔案 ===
df_cart = pd.read_csv(cart_file)
df_ga = pd.read_csv(ga_file)
df_mi = pd.read_csv(mi_file)

# === 解析 Selected_Feature_Indices 欄位（字串轉為 list） ===
cart_features = ast.literal_eval(df_cart["Selected_Feature_Indices"].iloc[0])
ga_features = ast.literal_eval(df_ga["Selected_Feature_Indices"].iloc[0])
mi_features = ast.literal_eval(df_mi["Selected_Feature_Indices"].iloc[0])

# === 對齊長度（補 NaN 以便存成表格） ===
max_len = max(len(cart_features), len(ga_features), len(mi_features))
cart_features += [None] * (max_len - len(cart_features))
ga_features += [None] * (max_len - len(ga_features))
mi_features += [None] * (max_len - len(mi_features))

# === 彙整成新 DataFrame ===
output_df = pd.DataFrame(
    {"FS_CART": cart_features, "FS_GA": ga_features, "FS_MI": mi_features}
)

# === 輸出新 CSV ===
save_path = os.path.join(fold_path, "Combined_FS.csv")
output_df.to_csv(save_path, index=False)

print(f"已完成，輸出至: {save_path}")
