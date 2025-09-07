# -*- coding: utf-8 -*-
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
from src.configs import TEST_SIZE, RANDOM_STATE

X = np.load("data/processed.npy", allow_pickle=True)
y = np.load("data/processed_y.npy", allow_pickle=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

clf = GaussianNB()
clf.fit(X_train, y_train)
pred = clf.predict(X_test)

acc = accuracy_score(y_test, pred)
rep = classification_report(y_test, pred)

open("reports/naive_bayes.txt", "w", encoding="utf-8").write(f"Accuracy: {acc:.4f}\n\n{rep}\n")
print(f"Accuracy: {acc:.4f}")
