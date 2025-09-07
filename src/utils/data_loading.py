# -*- coding: utf-8 -*-
import pandas as pd
from typing import List

def load_tabular_csv(path: str) -> pd.DataFrame:
    """تحميل ملف CSV جدولي."""
    return pd.read_csv(path)

def save_tabular_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)

def load_transactions_csv(path: str) -> List[List[str]]:
    """
    يقرأ ملف معاملات حيث كل سطر يمثل عملية شراء
    والعناصر مفصولة بفواصل، مثل:
    milk,bread,eggs
    bread,cheese
    """
    lines = open(path, "r", encoding="utf-8").read().strip().splitlines()
    transactions = [ [item.strip() for item in line.split(",") if item.strip()] for line in lines ]
    return transactions
