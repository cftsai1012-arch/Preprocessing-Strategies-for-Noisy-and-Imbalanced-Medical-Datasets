import os
import pandas as pd
import numpy as np
import random
from collections import Counter
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score
from deap import base, creator, tools, algorithms

# ===== GA 參數 =====
SEED = 42
GEN = 20
POP_SIZE = 40
CXPB = 0.6
MUTPB = 0.03
random.seed(SEED)
np.random.seed(SEED)

# ===== 路徑設定 =====
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output\FS_MI_output_80"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement\output\FS_MI_output_80"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients\output\FS_MI_output_80"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output\FS_MI_output_80"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output\FS_MI_output_80"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\6_Covertype\output\FS_MI_output_80"

fold_path1 = r""
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin\output\FS_MI_output_80"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\3_Musk (Version 1)\output\FS_MI_output_80"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction\output\FS_MI_output_80"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output\FS_MI_output_80"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\6_urban_land_cover\output\FS_MI_output_80"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features\output\FS_MI_output_80"
fold_path8 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon\output\FS_MI_output_80"
fold_path9 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\9_Dota2 Games Results\output\FS_MI_output_80"

fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon\output\FS_MI_output_80"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA\output\FS_MI_output_80"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\3_AR10P\output\FS_MI_output_80"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL\output\FS_MI_output_80"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\5_Yale\output\FS_MI_output_80"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity\output\FS_MI_output_80"
fold_path7 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171\output\FS_MI_output_80"


fold_path1 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85\output\FS_MI_output_80"
fold_path2 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\2_orlraws10P\output\FS_MI_output_80"
fold_path3 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output\FS_MI_output_80"
fold_path4 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output\FS_MI_output_80"
fold_path5 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output\FS_MI_output_80"
fold_path6 = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output\FS_MI_output_80"

ga_output_path = os.path.join(fold_path, "MI_GA_output")
os.makedirs(ga_output_path, exist_ok=True)

train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

results = []
fold_counts = []
all_retained_ids = []

# ===== DEAP 初始化 =====
try:
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
except:
    pass

toolbox = base.Toolbox()
toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

# ===== 第一次：5-fold 個別執行 GA，記錄被選樣本的 ID =====
for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    ids = train_df.iloc[:, 0].to_numpy()
    X_train = train_df.iloc[:, 1:-1].to_numpy()
    y_train = train_df.iloc[:, -1].to_numpy()

    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)
    X_test = test_df.iloc[:, 1:-1].to_numpy()
    y_test = test_df.iloc[:, -1].to_numpy()

    n_samples = len(X_train)

    toolbox.register(
        "individual",
        tools.initRepeat,
        creator.Individual,
        toolbox.attr_bool,
        n=n_samples,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate(ind):
        idx = [j for j, b in enumerate(ind) if b == 1]
        if len(idx) == 0:
            return (0.0,)
        X_sel = X_train[idx]
        y_sel = y_train[idx]
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
        clf.fit(X_sel, y_sel)
        y_prob = clf.predict_proba(X_test)
        auc = (
            roc_auc_score(y_test, y_prob[:, 1])
            if len(np.unique(y_test)) == 2
            else roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
        )
        return (auc,)

    toolbox.register("evaluate", evaluate)

    pop = toolbox.population(n=POP_SIZE)
    algorithms.eaSimple(pop, toolbox, cxpb=CXPB, mutpb=MUTPB, ngen=GEN, verbose=False)
    best = tools.selBest(pop, 1)[0]

    retained_idx = [j for j, b in enumerate(best) if b == 1]
    retained_ids = ids[retained_idx]
    all_retained_ids.extend(retained_ids)

# ===== 共識 ID（平均次數法）=====
id_counter = Counter(all_retained_ids)
avg_count = sum(id_counter.values()) / len(id_counter)
consensus_ids = {id_ for id_, count in id_counter.items() if count > avg_count}

all_classes = set()
for i in range(5):
    df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    y_all = df.iloc[:, -1].to_numpy()
    all_classes.update(np.unique(y_all))
all_classes = sorted(all_classes)
print(f"📌 全部應有類別: {[int(x) for x in all_classes]}")

# ===== 第二次：以共識 ID 重訓並測試 =====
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
        print(f"⚠️ Fold {i+1} 缺少類別：{missing_classes}，已跳過該折。")
        continue

    print(f"✅ Fold {i+1} 保留的類別: {current_classes}")

    n_orig = len(train_df)
    n_sel = len(train_df_filtered)
    fold_counts.append(f"{n_orig}:{n_sel}")

    # 儲存精簡資料
    train_df_filtered.to_csv(
        os.path.join(ga_output_path, f"fold_{i+1}_train_GA.csv"),
        index=False,
        header=False,
    )

    # 最終模型：XGBoost
    model = XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1)
    model.fit(X_sel, y_sel)
    y_pred = model.predict(X_test)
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
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "AUC": auc,
            "G-means": geometric_mean_score(y_test, y_pred, average="weighted"),
        }
    )

# ===== 輸出平均指標與共識資訊 =====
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
summary_dict["Consensus_ID_Count"] = len(consensus_ids)
summary_dict["Consensus_IDs"] = ",".join(map(str, sorted(consensus_ids)))

# 儲存 CSV
summary_df = pd.DataFrame([summary_dict])
summary_df.to_csv(os.path.join(ga_output_path, "MI_GA_xgb_output.csv"), index=False)
print(f"✅ 已完成：共識樣本數 = {len(consensus_ids)}，結果儲存於：{ga_output_path}")

# 共識 ID 另存一份
pd.DataFrame(sorted(consensus_ids), columns=["Consensus_ID"]).to_csv(
    os.path.join(ga_output_path, "consensus_ids.csv"), index=False
)
