# -*- coding: utf-8 -*-
"""
تشغيل التحضير المسبق للبيانات:
- اقرأ data/raw.csv
- نفّذ التنظيف + الترميز
- احفظ data/processed.npy و data/processed_y.npy و data/feature_names.json و pipeline.pkl
"""
import json, joblib
import numpy as np
import pandas as pd
from src.configs import TARGET_COLUMN
from src.utils.data_loading import load_tabular_csv
from src.utils.preprocessing import basic_clean_transform

RAW = "data/raw.csv"
X_OUT = "data/processed.npy"
Y_OUT = "data/processed_y.npy"
F_OUT = "data/feature_names.json"
P_OUT = "data/pipeline.pkl"

def main():
    df = load_tabular_csv(RAW)
    X, y, feature_names, pipeline = basic_clean_transform(df, target_col=TARGET_COLUMN)
    np.save(X_OUT, X)
    if y is not None:
        np.save(Y_OUT, y.to_numpy())
    json.dump(feature_names, open(F_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    joblib.dump(pipeline, P_OUT)
    print(f"Saved: {X_OUT}, {Y_OUT if y is not None else '(no y)'}, {F_OUT}, {P_OUT}")

if __name__ == "__main__":
    main()
