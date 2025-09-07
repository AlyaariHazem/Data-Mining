# -*- coding: utf-8 -*-
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.configs import K_CLUSTERS, RANDOM_STATE

# ملاحظة: إذا كانت البيانات تحتوي عمود target، فالمعالجة السابقة حفظته منفصلاً، لذا X هنا بدون هدف
X = np.load("data/processed.npy", allow_pickle=True)

kmeans = KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
labels = kmeans.fit_predict(X)

sil = silhouette_score(X, labels) if X.shape[0] > K_CLUSTERS else float('nan')
open("reports/kmeans.txt", "w", encoding="utf-8").write(f"Silhouette: {sil}\nCenters shape: {kmeans.cluster_centers_.shape}\n")
np.savetxt("data/kmeans_labels.csv", labels, fmt="%d", delimiter=",", header="cluster", comments="")
print(f"Silhouette: {sil}")
