import os
import time
import pandas as pd
import numpy as np
import random
from collections import Counter
from deap import base, creator, tools, algorithms
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score

# ===== GA 參數設定 =====
GEN = 20
POP_SIZE = 40
CXPB = 0.6
MUTPB = 0.03

# ===== 資料路徑設定 =====
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output"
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
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output\FS_CART_output"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output"

ga_output_path = os.path.join(fold_path, "CART_GA_output")
os.makedirs(ga_output_path, exist_ok=True)

train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

# ===== 建立 GA 個體類型 =====
try:
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
except Exception:
    pass

results = []
selected_features_all_abs = []  # 累積「原始欄位索引（絕對）」的被選特徵
start_time = time.time()

original_feature_count = None  # 不含 ID 的特徵總數

# ===== 五折執行 GA 特徵選擇與模型訓練（略過第 0 欄 ID）=====
for i in range(5):
    seed_base = 42 + i
    random.seed(seed_base)
    np.random.seed(seed_base)

    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    # 只取特徵欄：跳過 ID(0)，最後一欄為標籤
    feature_cols_abs = list(range(1, train_df.shape[1] - 1))  # 原始欄位索引（絕對）
    X_train_rel = train_df.iloc[:, feature_cols_abs].values  # 相對矩陣
    y_train = train_df.iloc[:, -1].values
    X_test_rel = test_df.iloc[:, feature_cols_abs].values
    y_test = test_df.iloc[:, -1].values

    if original_feature_count is None:
        original_feature_count = len(feature_cols_abs)  # 不含 ID 的特徵數

    n_features = X_train_rel.shape[1]  # 相對特徵數（= 不含 ID）

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register(
        "individual",
        tools.initRepeat,
        creator.Individual,
        toolbox.attr_bool,
        n_features,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def eval_individual(individual):
        # 避免空子集
        if sum(individual) == 0:
            return (0.0,)
        idx_rel = [j for j, bit in enumerate(individual) if bit == 1]  # 相對索引
        X_sel = X_train_rel[:, idx_rel]
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        scoring = "roc_auc_ovr" if len(np.unique(y_train)) > 2 else "roc_auc"
        scores = cross_val_score(model, X_sel, y_train, cv=5, scoring=scoring)
        return (scores.mean(),)

    toolbox.register("evaluate", eval_individual)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=1.0 / n_features)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=POP_SIZE)
    algorithms.eaSimple(pop, toolbox, cxpb=CXPB, mutpb=MUTPB, ngen=GEN, verbose=False)

    best_ind = tools.selBest(pop, 1)[0]
    selected_rel = [j for j, bit in enumerate(best_ind) if bit == 1]  # 相對索引
    # 轉回「原始欄位索引（絕對）」：+1 偏移，因為第 0 欄是 ID
    selected_abs = [feature_cols_abs[j] for j in selected_rel]
    selected_features_all_abs.extend(selected_abs)

# ===== 根據出現頻率產生最終特徵集合（使用「原始欄位索引（絕對）」）=====
feature_counter = Counter(selected_features_all_abs)
avg_occurrence = np.mean(list(feature_counter.values()))
final_selected_features_abs = sorted(
    [f for f, cnt in feature_counter.items() if cnt >= avg_occurrence]
)

# 防呆：若沒選到任何特徵，選擇出現次數最高的前 1 個
if len(final_selected_features_abs) == 0 and len(feature_counter) > 0:
    final_selected_features_abs = [max(feature_counter.items(), key=lambda x: x[1])[0]]

# === 用最終特徵（絕對索引；不含 ID）重新評估每一折 ===
final_results = []
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    X_train = train_df.iloc[:, final_selected_features_abs].values
    y_train = train_df.iloc[:, -1].values
    X_test = test_df.iloc[:, final_selected_features_abs].values
    y_test = test_df.iloc[:, -1].values

    model = XGBClassifier(eval_metric="logloss", random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    auc = (
        roc_auc_score(y_test, y_prob[:, 1])
        if len(np.unique(y_test)) == 2
        else roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
    )

    final_results.append(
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

# ===== 統計平均結果與資訊 =====
avg_results = pd.DataFrame(final_results).mean().to_dict()
elapsed = time.time() - start_time
hours, remainder = divmod(elapsed, 3600)
minutes, seconds = divmod(remainder, 60)

avg_results["Selected_Features"] = len(final_selected_features_abs)  # 不含 ID
avg_results["Original_Features"] = original_feature_count  # 不含 ID
avg_results["Reduction_Rate"] = round(
    1 - len(final_selected_features_abs) / original_feature_count, 4
)
avg_results["Selected_Feature_Indices"] = str(
    final_selected_features_abs
)  # 「原始欄位索引（絕對；>=1）」

# ===== 整理與輸出 =====
print("=== GA + XGBoost 特徵選取五折平均結果（基於最終特徵集；略過 ID） ===")

# 先把不需要寫進平均結果 CSV 的鍵移除（避免「被選特徵索引」出現在結果檔）
avg_results.pop("Selected_Feature_Indices", None)

for k, v in avg_results.items():
    print(f"{k:<25}: {v:.6f}" if isinstance(v, float) else f"{k:<25}: {v}")

elapsed = time.time() - start_time
hours, remainder = divmod(elapsed, 3600)
minutes, seconds = divmod(remainder, 60)
print(f"⏱️ 總執行時間：{int(hours)} 小時 {int(minutes)} 分 {seconds:.1f} 秒")

# 1) 儲存五折平均結果（不含 Selected_Feature_Indices）
output_path = os.path.join(ga_output_path, "GA_XGB_output.csv")
pd.DataFrame([avg_results]).to_csv(output_path, index=False)
print(f"\n✅ 五折平均結果儲存至：{output_path}")

# 2) 以「最終特徵」裁切並輸出每折 Train/Test（保留 ID 與標籤）
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    keep_cols = (
        [0] + final_selected_features_abs + [-1]
    )  # 保留 ID(0) + 選中特徵 + 標籤(-1)
    reduced_train = train_df.iloc[:, keep_cols]
    reduced_test = test_df.iloc[:, keep_cols]

    reduced_train.to_csv(
        os.path.join(ga_output_path, f"fold_{i+1}_train.csv"), index=False, header=False
    )
    reduced_test.to_csv(
        os.path.join(ga_output_path, f"fold_{i+1}_test.csv"), index=False, header=False
    )

# 3) 另存「最終特徵索引」：CSV 與 TXT（逗號分隔）
#    final_selected_features_abs 是「原始欄位索引（絕對；>=1；不含 ID）」。
sf_csv = os.path.join(ga_output_path, "selected_features.csv")
sf_txt = os.path.join(ga_output_path, "selected_features.txt")

# CSV：一欄一列的整潔格式（便於後續讀取與統計）
pd.DataFrame({"feature_index": final_selected_features_abs}).to_csv(sf_csv, index=False)

# TXT：單行逗號分隔（照你的需求）
with open(sf_txt, "w", encoding="utf-8") as f:
    f.write(",".join(map(str, final_selected_features_abs)))

print(
    f"\n🎯 最終特徵數：{len(final_selected_features_abs)}（從原始 {original_feature_count} 中選出；不含 ID）"
)
print(f"📂 每折最終 Train/Test 資料已儲存至：{ga_output_path}")
print(f"📝 已輸出最終特徵索引：\n    - CSV：{sf_csv}\n    - TXT（逗號分隔）：{sf_txt}")
