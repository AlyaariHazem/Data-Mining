# -*- coding: utf-8 -*-
import numpy as np, json
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from src.configs import TARGET_COLUMN, TEST_SIZE, RANDOM_STATE

X = np.load("data/processed.npy", allow_pickle=True)
y = np.load("data/processed_y.npy", allow_pickle=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

clf = DecisionTreeClassifier(random_state=RANDOM_STATE)
clf.fit(X_train, y_train)
pred = clf.predict(X_test)

acc = accuracy_score(y_test, pred)
rep = classification_report(y_test, pred)

open("reports/decision_tree.txt", "w", encoding="utf-8").write(f"Accuracy: {acc:.4f}\n\n{rep}\n")
print(f"Accuracy: {acc:.4f}")

# رسم الشجرة (اختياري)
plt.figure(figsize=(12, 8))
plot_tree(clf, filled=True, max_depth=3, fontsize=8)
plt.tight_layout()
plt.savefig("reports/decision_tree_tree.png")
