import os
import numpy as np
import pandas as pd
from collections import Counter

from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from imblearn.under_sampling import EditedNearestNeighbours

# =========================
# 你只要改這裡：放很多資料夾
# =========================
fold_paths = [
    # (10)
    r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset_sampling\10\4_OnlineNewsPopularity\output",
    # # (100)
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\100\4_Drug_induced_Autoimmunity_Prediction\output",
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\100\7_pd_speech_features\output",
    # # (1000)
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\1000\1_colon\output",
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\1000\4_DLBCL\output",
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\1000\6_toxicity\output",
    # # (10000)
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\10000\1_GLI_85\output",
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\10000\3_CLL_SUB_111\output",
    # r"C:\Users\user\Desktop\YH\Dataset_sampling\10000\4_GLA_BRA_180\output",s
]

SEED = 42  # ✅ 每一折統一用 42


def smoteenn_train_only(train_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    train_df: 原始讀入的 train（含 ID 與 label）
    回傳：
      - 若 SMOTEENN 可用：刪 ID + 做完 SMOTEENN 的 train
      - 若 SMOTEENN 不可用：僅刪 ID、不做 sampling
    """
    # 1) 刪掉 ID(第0欄)，最後一欄是 label
    df = train_df.drop(columns=[0])
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    counts = Counter(y)
    min_count = min(counts.values())

    # 2) 檢查是否可做 SMOTE（SMOTEENN 裡的 SMOTE 也需要至少 2 筆）
    if min_count < 2:
        print(f"⚠️ [WARNING] SMOTEENN skipped: class sample size < 2 → {dict(counts)}")
        print("    → Use original training set (ID removed, no sampling)\n")
        return df

    # 3) 建 SMOTEENN
    k = min(5, min_count - 1)
    smote = SMOTE(sampling_strategy="auto", random_state=seed, k_neighbors=k)

    # ENN：會把疑似噪音/邊界點刪掉
    enn = EditedNearestNeighbours(n_neighbors=3)

    sampler = SMOTEENN(smote=smote, enn=enn, random_state=seed)
    X_res, y_res = sampler.fit_resample(X, y)

    res = np.column_stack([X_res, y_res])
    return pd.DataFrame(res)


def drop_id_keep_label(test_df: pd.DataFrame) -> pd.DataFrame:
    """test 只刪 ID，不做 sampling"""
    return test_df.drop(columns=[0])


def get_fold_files(folder: str):
    """抓 train/test 檔，並做基本配對檢查"""
    train_files = sorted(
        [f for f in os.listdir(folder) if "train" in f and f.endswith(".csv")]
    )
    test_files = sorted(
        [f for f in os.listdir(folder) if "test" in f and f.endswith(".csv")]
    )

    if len(train_files) == 0 or len(test_files) == 0:
        raise FileNotFoundError(f"No train/test csv files found in: {folder}")

    if len(train_files) != len(test_files):
        raise ValueError(
            f"train/test 檔案數量不一致 in {folder}\n"
            f"train={len(train_files)}, test={len(test_files)}"
        )

    return train_files, test_files


# =========================
# 主程式：逐資料夾依序跑
# =========================
for fold_path in fold_paths:
    print("=" * 90)
    print(f"📁 Processing dataset folder: {fold_path}")

    # 輸出資料夾（每個資料集各自一份）
    out_root = os.path.join(fold_path, "output_sampling")
    out_dir = os.path.join(out_root, "SMOTEENN")
    os.makedirs(out_dir, exist_ok=True)

    train_files, test_files = get_fold_files(fold_path)

    # ===== 逐 fold 處理並輸出 =====
    for i in range(len(train_files)):
        seed = SEED  # ✅ 每一折固定 42

        train_path = os.path.join(fold_path, train_files[i])
        test_path = os.path.join(fold_path, test_files[i])

        train_df = pd.read_csv(train_path, header=None)
        test_df = pd.read_csv(test_path, header=None)

        train_res = smoteenn_train_only(train_df, seed=seed)
        test_no_id = drop_id_keep_label(test_df)

        out_train = os.path.join(out_dir, f"fold_{i+1}_train.csv")
        out_test = os.path.join(out_dir, f"fold_{i+1}_test.csv")

        train_res.to_csv(out_train, index=False, header=False)
        test_no_id.to_csv(out_test, index=False, header=False)

        y_after = train_res.iloc[:, -1].values
        print(
            f"[fold {i+1}] train after SMOTEENN class counts:", dict(Counter(y_after))
        )
        print(f"[fold {i+1}] saved -> {out_train}")
        print(f"[fold {i+1}] saved -> {out_test}\n")

    print(f"✅ Done for this dataset. Output folder: {out_dir}")

print("\n🎉 全部資料夾都完成！")
