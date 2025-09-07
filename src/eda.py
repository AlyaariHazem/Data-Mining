# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt

# قراءة البيانات الخام
df = pd.read_csv("data/raw.csv")

# معلومات عامة
with open("reports/eda_overview.txt", "w", encoding="utf-8") as f:
    f.write(str(df.info()) + "\n\n")
    f.write(str(df.describe(include="all")) + "\n\n")

# مثال رسوم بسيطة
for col in df.columns[:5]:  # أول 5 أعمدة فقط لتكون خفيفة
    plt.figure()
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col].hist(bins=30)
        plt.title(f"Histogram: {col}")
    else:
        df[col].value_counts().head(20).plot(kind="bar")
        plt.title(f"Top categories: {col}")
    plt.tight_layout()
    plt.savefig(f"reports/eda_{col}.png")
    plt.close()
print("EDA done. See reports/ directory.")
