# -*- coding: utf-8 -*-
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
from src.configs import MIN_SUPPORT, METRIC, MIN_THRESHOLD
from src.utils.data_loading import load_transactions_csv

# يتوقع ملف معاملات بسيط: data/transactions.csv
transactions = load_transactions_csv("data/transactions.csv")

te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

freq = apriori(df, min_support=MIN_SUPPORT, use_colnames=True)
rules = association_rules(freq, metric=METRIC, min_threshold=MIN_THRESHOLD)

rules.sort_values(by=["lift", "confidence", "support"], ascending=False, inplace=True)
rules.to_csv("reports/apriori_rules.csv", index=False)
print("Saved reports/apriori_rules.csv", rules.shape)
