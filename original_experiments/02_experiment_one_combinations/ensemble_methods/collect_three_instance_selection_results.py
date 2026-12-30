import os
import pandas as pd

# === 資料夾基底路徑（獨立出來，方便切換資料集）===
# (10)
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\6_Covertype\output"

# (100)
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output"


# === 三個方法的檔案路徑 ===
ga_file = os.path.join(fold_path, "IS_CNN_output", "consensus_ids.csv")
mi_file = os.path.join(fold_path, "IS_ENN_output", "consensus_ids.csv")
cart_file = os.path.join(fold_path, "IS_GA_output", "consensus_ids.csv")

# === 讀取三個檔案（每個都是單欄，無標題）===
ga_features = pd.read_csv(ga_file, header=None).iloc[:, 0].tolist()
mi_features = pd.read_csv(mi_file, header=None).iloc[:, 0].tolist()
cart_features = pd.read_csv(cart_file, header=None).iloc[:, 0].tolist()

# === 對齊長度（補 NaN 以便存成表格）===
max_len = max(len(ga_features), len(mi_features), len(cart_features))
ga_features += [None] * (max_len - len(ga_features))
mi_features += [None] * (max_len - len(mi_features))
cart_features += [None] * (max_len - len(cart_features))

# === 彙整成新 DataFrame ===
output_df = pd.DataFrame(
    {
        "IS_CNN": ga_features,
        "IS_ENN": mi_features,
        "IS_GA": cart_features,
    }
)

# === 輸出新 CSV ===
save_path = os.path.join(fold_path, "Combined_IS.csv")
output_df.to_csv(save_path, index=False)

print(f"✅ 已完成，輸出至: {save_path}")
