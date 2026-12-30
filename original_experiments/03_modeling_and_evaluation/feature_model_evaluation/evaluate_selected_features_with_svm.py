import os
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from imblearn.metrics import geometric_mean_score

# 資料夾與特徵設定
fold_path = r"C:\Users\USER\OneDrive\桌面\中央資管所資料\論文研究主題\Dataset\5_urban_land_cover_城市土地覆蓋\urban+land+cover\5_fold_output"
selected_features = [
    6,
    7,
    11,
    18,
    22,
    27,
    39,
    40,
    68,
    100,
    110,
    1,
    10,
    41,
    55,
    61,
    87,
    89,
    92,
    102,
    145,
    9,
    45,
    132,
    28,
]

# 取得 train/test 檔案
train_files = sorted([f for f in os.listdir(fold_path) if "train" in f])
test_files = sorted([f for f in os.listdir(fold_path) if "test" in f])

# 儲存結果
results = {
    "Model": ["SVM"],
    "Accuracy": [],
    "Precision": [],
    "Recall": [],
    "AUC": [],
    "F1-score": [],
    "G-means": [],
}

# 模型初始化（啟用 probability 才能計算 AUC）
model = SVC(kernel="linear", probability=True, random_state=42)

# 五折評估
accs, precs, recalls, aucs, f1s, gms = [], [], [], [], [], []

for i in range(5):
    train_df = pd.read_csv(os.path.join(fold_path, train_files[i]), header=None)
    test_df = pd.read_csv(os.path.join(fold_path, test_files[i]), header=None)

    X_train = train_df.iloc[:, selected_features].to_numpy()
    y_train = train_df.iloc[:, -1]
    X_test = test_df.iloc[:, selected_features].to_numpy()
    y_test = test_df.iloc[:, -1]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    if len(np.unique(y_test)) == 2:  # 二元分類
        auc = roc_auc_score(y_test, y_prob[:, 1])  # 取出類別 1 的機率
    else:  # 多分類
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")

    accs.append(accuracy_score(y_test, y_pred))
    precs.append(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recalls.append(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1s.append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    aucs.append(auc)
    gms.append(geometric_mean_score(y_test, y_pred, average="weighted"))

# 儲存平均結果
results["Accuracy"].append(np.mean(accs))
results["Precision"].append(np.mean(precs))
results["Recall"].append(np.mean(recalls))
results["AUC"].append(np.mean(aucs))
results["F1-score"].append(np.mean(f1s))
results["G-means"].append(np.mean(gms))

# 顯示結果
results_df = pd.DataFrame(results)
print(results_df)

# 可選：另存為 CSV
# results_df.to_csv("svm_5_fold_results.csv", index=False)
