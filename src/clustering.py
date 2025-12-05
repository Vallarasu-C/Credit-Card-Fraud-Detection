from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np


def run_kmeans(X):
    kmeans = KMeans(n_clusters=2, random_state=42)
    clusters = kmeans.fit_predict(X)
    sil = silhouette_score(X, clusters)
    return clusters, sil