import os
import pandas as pd

# === 多個資料夾 ===
fold_paths = [
    # (10)
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\1_Connectionist Bench\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\2_Libras Movement\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\3_Hepatitis C Virus (HCV) for Egyptian patients\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\4_OnlineNewsPopularity\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\5_Body signal of smoking\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10\6_Covertype\output",
    # # (100)
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\2_darwin\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\3_Musk (Version 1)\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\4_Drug_induced_Autoimmunity_Prediction\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\5_Hill-Valley\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\6_urban_land_cover\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\7_pd_speech_features\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\8_madelon\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\100\9_Dota2 Games Results\output",
    # # (1000)
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\1_colon\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\2_GLIOMA\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\3_AR10P\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\4_DLBCL\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\5_Yale\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\6_toxicity\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\1000\7_TOX_171\output",
    # # (10000)
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\1_GLI_85\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\2_orlraws10P\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\3_CLL_SUB_111\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\4_GLA_BRA_180\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\5_SMK_CAN_187\output",
    # r"C:\Users\USER\OneDrive\桌面\中央資管所資料\0_論文\論文研究主題_碩二\Dataset\10000\6_arcene\output",
]

# === 主程式 ===
for fold_path in fold_paths:
    print(f"\n📁 處理資料夾：{fold_path}")

    # === 檔案路徑設定 ===
    in_path = os.path.join(
        fold_path, "IS_Ensembling", "IS_EnsemblingMethods_subsets.csv"
    )
    out_path = os.path.join(
        fold_path, "IS_Ensembling", "IS_EnsemblingMethods_subsets_total.csv"
    )

    if not os.path.exists(in_path):
        print(f"⚠️ 找不到 {in_path}，略過")
        continue

    # === 讀檔（支援中文）===
    df = pd.read_csv(in_path, header=None, encoding="utf-8-sig")

    # === A2:A13 作為欄位名稱；B2:B13 作為逗號分隔的內容 ===
    col_names = df.iloc[1:13, 0].astype(str).str.strip().tolist()  # A2~A13
    b_series = df.iloc[1:13, 1]  # B2~B13（可能有 NaN）
    b_series = b_series.where(b_series.notna(), "").astype(str)  # 轉字串並處理 NaN

    # === 轉成「每欄一串值（去逗號、去空白、直排）」的 dict ===
    data_dict = {}
    for name, raw in zip(col_names, b_series):
        # 同時把全形逗號替換成半形，避免混用
        tokens = [
            t.strip() for t in raw.replace("，", ",").split(",") if t.strip() != ""
        ]
        data_dict[name] = tokens

    # === 對齊成同高表格（以最長欄為準，其他補空字串）===
    max_len = max((len(v) for v in data_dict.values()), default=0)
    result = pd.DataFrame(
        {k: v + [""] * (max_len - len(v)) for k, v in data_dict.items()}
    )

    # === 輸出結果（utf-8-sig 編碼）===
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    result.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"✅ 已輸出：{out_path} ({result.shape[1]} 欄)")

print("\n🎯 所有資料夾的 IS_EnsemblingMethods_subsets_total.csv 皆已生成完成！")
