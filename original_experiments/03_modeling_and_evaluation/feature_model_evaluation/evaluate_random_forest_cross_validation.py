# baseline：不做任何特徵選擇，直接使用 Random Forest 進行分類
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from imblearn.metrics import geometric_mean_score
from sklearn.ensemble import RandomForestClassifier

# 讀取資料集
df = pd.read_csv(
    "Replace with the reader's file",
    header=None,
)
df.replace("?", np.nan, inplace=True)
df.dropna(inplace=True)
print(f"處理後的總比數: {len(df)}")

# 分割 X (features) 和 y (target)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
y = y.astype(int)  # 確保是整數類別

# 5 折交叉驗證
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

acc_scores = []
precision_scores = []
recall_scores = []
f1_scores = []
auc_scores = []
gmean_scores = []

for fold, (train_index, test_index) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # 建立 Random Forest 分類器
    model = RandomForestClassifier(
        # n_estimators=100,
        # max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # 預測
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # 評估指標
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )
    gmean = geometric_mean_score(y_test, y_pred, average="weighted")

    # AUC 分類：判斷是二分類還是多分類
    try:
        if len(np.unique(y)) == 2:
            auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        else:
            auc = roc_auc_score(
                y_test, y_pred_proba, multi_class="ovr", average="weighted"
            )
    except ValueError as e:
        print(f"第 {fold} 折 AUC 無法計算：{e}")
        auc = np.nan

    # 儲存指標
    acc_scores.append(acc)
    precision_scores.append(precision)
    recall_scores.append(recall)
    f1_scores.append(f1)
    auc_scores.append(auc)
    gmean_scores.append(gmean)

# 平均結果輸出
print("\n======= 5 折平均結果 =======")
print(f"Average Accuracy:  {np.mean(acc_scores):.4f}")
print(f"Average Precision: {np.mean(precision_scores):.4f}")
print(f"Average Recall:    {np.mean(recall_scores):.4f}")
print(f"Average F1-score:  {np.mean(f1_scores):.4f}")
print(f"Average AUC:       {np.nanmean(auc_scores):.4f}")
print(f"Average G-Mean:    {np.mean(gmean_scores):.4f}")
