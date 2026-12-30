import os
import pandas as pd
from itertools import combinations
from collections import Counter

# 原始特徵數
org_features = 

# 特徵集定義
FS_CART = []
FS_MI = []
FS_GA = []

fs_dict = {"CART": set(FS_CART), "MI": set(FS_MI), "GA": set(FS_GA)}

# 資料夾與輸出檔名
fold_path = r"\FS_Ensembling"
os.makedirs(fold_path, exist_ok=True)
output_path = os.path.join(fold_path, "FS_EnsemblingMethods_subsets.csv")

# 儲存所有結果的 list
results = []


def append_result(method_name, features):
    features_sorted = sorted(features)
    feature_str = ", ".join(map(str, features_sorted))
    count = len(features_sorted)
    reduction_rate = round(1 - count / org_features, 4)

    results.append(
        {
            "Method": method_name,
            "Feature Indexes": feature_str,
            "Ensemble Features": count,
            "Reduction Rate": reduction_rate,
            "Original Features": org_features,
        }
    )


# ➤ 加入原始子集
for method_name, features in fs_dict.items():
    append_result(f"{method_name} 原始", features)

# 兩兩聯集與交集
for name1, name2 in combinations(fs_dict.keys(), 2):
    # 聯集
    union = fs_dict[name1] | fs_dict[name2]
    append_result(f"{name1} ∪ {name2}", union)

    # 交集
    intersection = fs_dict[name1] & fs_dict[name2]
    append_result(f"{name1} ∩ {name2}", intersection)

# 三組聯集
all_union = fs_dict["CART"] | fs_dict["MI"] | fs_dict["GA"]
append_result("CART ∪ MI ∪ GA", all_union)

# 三組交集
all_intersection = fs_dict["CART"] & fs_dict["MI"] & fs_dict["GA"]
append_result("CART ∩ MI ∩ GA", all_intersection)

# 多重交集（出現在至少兩個集合中的特徵）
all_features = FS_CART + FS_MI + FS_GA
feature_counts = Counter(all_features)
multi_intersection = [f for f, count in feature_counts.items() if count >= 2]
append_result("CART MI GA 多重交集", multi_intersection)

# 寫入同一個 CSV，並依照指定順序排列
df_all = pd.DataFrame(results)

# 自訂排序順序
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

# 依照 desired_order 排序
df_all["SortOrder"] = df_all["Method"].apply(
    lambda x: desired_order.index(x) if x in desired_order else 999
)
df_all = df_all.sort_values("SortOrder").drop(columns="SortOrder")

# 寫入 CSV
df_all.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"✅ 檔案已輸出至：{output_path}")
