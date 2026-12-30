import os
import pandas as pd
from itertools import combinations
from collections import Counter

# ===== 原始特徵數 =====
org_features = 196

# ===== 基底資料夾路徑 =====
# (100)
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset_sampling\100\4_Drug_induced_Autoimmunity_Prediction\output\output_sampling\SMOTE"

# ===== 特徵集（從 Combined_FS.csv 讀取） =====
compare_file = os.path.join(fold_path, "Combined_FS.csv")
df_compare = pd.read_csv(compare_file)

FS_CART = df_compare["FS_CART"].dropna().astype(int).tolist()
FS_MI = df_compare["FS_MI"].dropna().astype(int).tolist()
FS_GA = df_compare["FS_GA"].dropna().astype(int).tolist()

fs_dict = {"CART": set(FS_CART), "MI": set(FS_MI), "GA": set(FS_GA)}

# ===== 輸出資料夾 =====
ensembling_path = os.path.join(fold_path, "FS_Ensembling")
os.makedirs(ensembling_path, exist_ok=True)

# ==================================================
# 第一個檔案：各子集「垂直列出數字」
# ==================================================
subsets = {}

# ➤ 原始子集
for name, features in fs_dict.items():
    subsets[f"{name} 原始"] = sorted(features)

# ➤ 兩兩聯集 & 交集
for n1, n2 in combinations(fs_dict.keys(), 2):
    subsets[f"{n1} ∪ {n2}"] = sorted(fs_dict[n1] | fs_dict[n2])
    subsets[f"{n1} ∩ {n2}"] = sorted(fs_dict[n1] & fs_dict[n2])

# ➤ 三組聯集 & 交集
subsets["CART ∪ MI ∪ GA"] = sorted(fs_dict["CART"] | fs_dict["MI"] | fs_dict["GA"])
subsets["CART ∩ MI ∩ GA"] = sorted(fs_dict["CART"] & fs_dict["MI"] & fs_dict["GA"])

# ➤ 多重交集（出現在至少兩個集合）
all_features = FS_CART + FS_MI + FS_GA
feature_counts = Counter(all_features)
multi_intersection = sorted([f for f, c in feature_counts.items() if c >= 2])
subsets["CART MI GA 多重交集"] = multi_intersection

# ➤ 組成 DataFrame（直式對齊）
max_len = max(len(v) for v in subsets.values())
for k in subsets:
    subsets[k] += [None] * (max_len - len(subsets[k]))

df_subsets = pd.DataFrame(subsets)

# ➤ 欄位順序
desired_order = [
    "CART 原始",
    "MI 原始",
    "GA 原始",
    "CART ∪ MI",
    "CART ∪ GA",
    "MI ∪ GA",
    "CART ∪ MI ∪ GA",
    "CART ∩ MI",
    "CART ∩ GA",
    "MI ∩ GA",
    "CART ∩ MI ∩ GA",
    "CART MI GA 多重交集",
]
df_subsets = df_subsets[desired_order]

# ➤ 輸出
subsets_path = os.path.join(ensembling_path, "FS_EnsemblingMethods_subsets.csv")
df_subsets.to_csv(subsets_path, index=False, encoding="utf-8-sig")

# ==================================================
# 第二個檔案：方法結果（instances / reduction rate / selected instance）
# ==================================================
results = []
for method, features in subsets.items():
    selected_instance = len([f for f in features if f is not None])  # 實際選中數量
    reduction_rate = round(1 - selected_instance / org_features, 4)
    results.append(
        {
            "Ensemble Instances": method,
            "Selected Instance": selected_instance,
            "Reduction Rate": reduction_rate,
            "Original Instances": org_features,
        }
    )

df_results = pd.DataFrame(results)

# ➤ 照指定順序排序
df_results["SortOrder"] = df_results["Ensemble Instances"].apply(
    lambda x: desired_order.index(x) if x in desired_order else 999
)
df_results = df_results.sort_values("SortOrder").drop(columns="SortOrder")

# ➤ 輸出
results_path = os.path.join(ensembling_path, "FS_EnsemblingMethods_subsets_result.csv")
df_results.to_csv(results_path, index=False, encoding="utf-8-sig")

print(f"✅ 已輸出兩個檔案：\n{subsets_path}\n{results_path}")
