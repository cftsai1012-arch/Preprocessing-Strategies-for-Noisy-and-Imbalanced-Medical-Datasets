import os
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

# 特徵子集定義
feature_sets = {
    "CART∪MI": [],
    "CART∪GA": [],
    "GA∪MI": [],
    "CART∪MI∪GA": [],
    "CART∩MI": [],
    "CART∩GA": [],
    "GA∩MI": [],
    "CART∩MI∩GA": [],
    "CART_MI_GA": [],
}

# 資料夾位置
fold_path = r"\output"

# 預測評估函數
from imblearn.metrics import geometric_mean_score


def evaluate_model(y_true, y_pred, y_prob):
    # AUC 計算方式依類別數與 y_prob 維度判斷
    if len(np.unique(y_true)) == 2:
        # 二分類：取出陽性類別的機率
        auc = roc_auc_score(y_true, y_prob[:, 1])
    else:
        # 多分類：機率要是 (n_samples, n_classes)
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    gm = geometric_mean_score(y_true, y_pred, average="weighted")

    return {
        "Accuracy": acc,
        "F1-score": f1,
        "Precision": prec,
        "Recall": recall,
        "AUC": auc,
        "G-mean": gm,
    }


# 主程式
results = []

for subset_name, features in feature_sets.items():
    print(f"處理特徵子集：{subset_name}")
    metrics_accum = {
        "Accuracy": 0,
        "F1-score": 0,
        "Precision": 0,
        "Recall": 0,
        "AUC": 0,
        "G-mean": 0,
    }

    for fold in range(1, 6):
        train_path = os.path.join(fold_path, f"fold_{fold}_train.csv")
        test_path = os.path.join(fold_path, f"fold_{fold}_test.csv")

        # 讀取資料
        train_df = pd.read_csv(train_path, header=None)
        test_df = pd.read_csv(test_path, header=None)

        # 分離特徵與標籤
        X_train = train_df.iloc[:, features]
        y_train = train_df.iloc[:, -1]
        X_test = test_df.iloc[:, features]
        y_test = test_df.iloc[:, -1]

        # 若標籤為文字，轉為數值
        if y_train.dtype == "object":
            le = LabelEncoder()
            y_train = le.fit_transform(y_train)
            y_test = le.transform(y_test)

        # 模型訓練與預測
        model = XGBClassifier(eval_metric="logloss", random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        # 評估指標
        fold_metrics = evaluate_model(y_test, y_pred, y_prob)
        for key in metrics_accum:
            metrics_accum[key] += fold_metrics[key]

    # 平均5折結果
    avg_metrics = {key: round(metrics_accum[key] / 5, 6) for key in metrics_accum}
    avg_metrics["Feature_Set"] = subset_name
    results.append(avg_metrics)

# 存成 CSV
output_df = pd.DataFrame(results)

# 調整欄位順序，讓 Feature_Set 放在第一欄
cols = ["Feature_Set"] + [col for col in output_df.columns if col != "Feature_Set"]
output_df = output_df[cols]

# 設定編碼為 utf-8-sig 避免亂碼，讓 Excel 也能正確開啟
output_folder = os.path.join(fold_path, "FS_Ensembling")
os.makedirs(output_folder, exist_ok=True)
output_csv_path = os.path.join(output_folder, "FS_Ensemble_9result.csv")
output_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")

print(f"\n✅ 所有結果已輸出至：{output_csv_path}")
