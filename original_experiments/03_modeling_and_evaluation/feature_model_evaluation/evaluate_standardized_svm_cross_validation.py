# baseline：不做任何特徵選擇，直接使用 SVM 進行分類，kernal=linear
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from imblearn.metrics import geometric_mean_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, label_binarize

# 讀取資料集
df = pd.read_csv(
    "Replace with the reader's file",
    header=None,
)
df.replace("?", np.nan, inplace=True)  # 將問號標記的遺漏值替換為 np.nan
df.dropna(inplace=True)  # 刪除有遺漏值的列
print(f"處理後的總比數: {len(df)}")

# 分割 X (features) 和 y (target)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 確保 y 是整數類別（如果需要）
y = y.astype(int)

# 特徵標準化（SVM 對尺度敏感）
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 定義 5 折交叉驗證
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 儲存各指標的列表
acc_scores = []
precision_scores = []
recall_scores = []
f1_scores = []
gmean_scores = []
auc_scores = []

# 獲取所有類別（用於 AUC）
classes = np.unique(y)

# 進行交叉驗證
for fold, (train_index, test_index) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # 建立 SVM 模型（線性核、啟用機率預測）
    model = SVC(kernel="linear", probability=True, random_state=42)
    model.fit(X_train, y_train)

    # 預測類別與機率
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # 計算各種指標
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )
    gmean = geometric_mean_score(y_test, y_pred, average="weighted")

    # 對 y_test 做 one-hot 編碼以計算 AUC
    y_test_binarized = label_binarize(y_test, classes=classes)

    # 計算 AUC 分數
    try:
        auc = roc_auc_score(
            y_test_binarized, y_proba, average="weighted", multi_class="ovr"
        )
    except ValueError:
        # 某些 fold 若只有一類，AUC 無法計算
        print(f"第 {fold} 折 AUC 無法計算")
        auc = np.nan

    # 印出每一折結果（可選）
    print(f"\n第 {fold} 折結果：")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  G-Mean:    {gmean:.4f}")
    print(f"  AUC:       {auc:.4f}" if not np.isnan(auc) else "  AUC:       無法計算")

    # 儲存結果
    acc_scores.append(acc)
    precision_scores.append(precision)
    recall_scores.append(recall)
    f1_scores.append(f1)
    gmean_scores.append(gmean)
    auc_scores.append(auc)

# 印出 5 折平均結果（排除無法計算的 AUC）
print("\n======= 5 折平均結果 =======")
print(f"Average Accuracy:  {np.mean(acc_scores):.4f}")
print(f"Average Precision: {np.mean(precision_scores):.4f}")
print(f"Average Recall:    {np.mean(recall_scores):.4f}")
print(f"Average F1-score:  {np.mean(f1_scores):.4f}")
print(f"Average AUC:       {np.nanmean(auc_scores):.4f}")
print(f"Average G-Mean:    {np.mean(gmean_scores):.4f}")
