import os
import pandas as pd
from itertools import combinations
from collections import Counter

# 原始樣本數
org_instances = 1385

# 樣本集定義
IS_ENN = []
IS_CNN = []
IS_GA = []

is_dict = {"ENN": set(IS_ENN), "CNN": set(IS_CNN), "GA": set(IS_GA)}

# 資料夾與輸出檔名
fold_path = r"\IS_Ensembling"
os.makedirs(fold_path, exist_ok=True)
output_path = os.path.join(fold_path, "IS_EnsemblingMethods_subsets_total.csv")

# 儲存所有結果的 list
results = []


def append_result(method_name, instances):
    instances_sorted = sorted(instances)
    instance_str = ", ".join(map(str, instances_sorted))
    count = len(instances_sorted)
    reduction_rate = round(1 - count / org_instances, 4)

    results.append(
        {
            "Method": method_name,
            "Instance Indexes": instance_str,
            "Ensemble Instances": count,
            "Reduction Rate": reduction_rate,
            "Original Instances": org_instances,
        }
    )


# ➤ 加入原始子集
for method_name, instances in is_dict.items():
    append_result(f"{method_name} 原始", instances)

# 兩兩聯集與交集
for name1, name2 in combinations(is_dict.keys(), 2):
    # 聯集
    union = is_dict[name1] | is_dict[name2]
    append_result(f"{name1} ∪ {name2}", union)

    # 交集
    intersection = is_dict[name1] & is_dict[name2]
    append_result(f"{name1} ∩ {name2}", intersection)

# 三組聯集
all_union = is_dict["ENN"] | is_dict["CNN"] | is_dict["GA"]
append_result("ENN ∪ CNN ∪ GA", all_union)

# 三組交集
all_intersection = is_dict["ENN"] & is_dict["CNN"] & is_dict["GA"]
append_result("ENN ∩ CNN ∩ GA", all_intersection)

# 多重交集（出現在至少兩個集合中的樣本）
all_instances = IS_ENN + IS_CNN + IS_GA
instance_counts = Counter(all_instances)
multi_intersection = [i for i, count in instance_counts.items() if count >= 2]
append_result("ENN CNN GA 多重交集", multi_intersection)

# 寫入同一個 CSV，並依照指定順序排列
df_all = pd.DataFrame(results)

# 自訂排序順序
desired_order = [
    "ENN 原始",
    "CNN 原始",
    "GA 原始",
    "ENN ∪ CNN",
    "ENN ∪ GA",
    "CNN ∪ GA",
    "ENN ∪ CNN ∪ GA",
    "ENN ∩ CNN",
    "ENN ∩ GA",
    "CNN ∩ GA",
    "ENN ∩ CNN ∩ GA",
    "ENN CNN GA 多重交集",
]

# 依照 desired_order 排序
df_all["SortOrder"] = df_all["Method"].apply(
    lambda x: desired_order.index(x) if x in desired_order else 999
)
df_all = df_all.sort_values("SortOrder").drop(columns="SortOrder")

# 寫入 CSV
df_all.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"✅ 檔案已輸出至：{output_path}")
