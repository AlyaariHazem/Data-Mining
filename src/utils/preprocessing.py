# -*- coding: utf-8 -*-
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def basic_clean_transform(df: pd.DataFrame, target_col: str=None):
    """
    تنظيف أساسي + تحويل (ترميز الفئات OneHot).
    - إزالة السجلات المكرَّرة
    - تعويض القيم المفقودة: الوسيط للرقمية، الأكثر شيوعاً للفئوية
    - ترميز الفئوية OneHot
    يعاد: مصفوفة X (numpy) و y (Series أو None) وأسماء الميزات بعد الترميز.
    """
    df = df.copy()
    df = df.drop_duplicates()

    y = None
    if target_col and target_col in df.columns:
        y = df[target_col]
        X_df = df.drop(columns=[target_col])
    else:
        X_df = df

    numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    cat_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_tf, numeric_cols),
            ("cat", cat_tf, cat_cols),
        ]
    )

    X = pre.fit_transform(X_df)
    # أسماء الميزات بعد OneHot
    feature_names = []
    feature_names += numeric_cols
    if cat_cols:
        # الحصول على أسماء مخرجات OneHot
        ohe = pre.named_transformers_["cat"].named_steps["onehot"]
        ohe_names = ohe.get_feature_names_out(cat_cols).tolist()
        feature_names += ohe_names

    return X, y, feature_names, pre
