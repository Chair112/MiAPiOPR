# -*- coding: utf-8 -*-
"""Собирает ноутбук practice2.ipynb (кластеризация)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 2. Кластеризация

**Цель:** изучить алгоритмы кластеризации K-means, DBSCAN и иерархическую
кластеризацию, научиться выбирать число кластеров и оценивать качество.

**Задание:** воспроизвести примеры методички (ручной K-means, подбор k, кластеризация
цифр, сравнение алгоритмов, дендрограмма, DBSCAN на ирисах) и ответить на вопрос:
какую разделяющую поверхность строит DBSCAN и можно ли построить её так же, как для
K-means.
""")

md("## 1. Импорт библиотек")
code(r"""
import json
import time
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import dendrogram, linkage

from sklearn.cluster import (AffinityPropagation, AgglomerativeClustering, DBSCAN,
                             KMeans, SpectralClustering)
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             completeness_score, homogeneity_score,
                             silhouette_score, v_measure_score)
from sklearn.preprocessing import scale

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
FIG = Path("figures")
DATA = Path("data")
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
R = {}

import sklearn
print("numpy:", np.__version__, "| scikit-learn:", sklearn.__version__)
""")

md("""
## 2. Синтетические данные: три кластера

Сгенерируем 150 точек трёх гауссовых кластеров (по 50 точек).
""")

code(r"""
np.random.seed(42)
X = np.zeros((150, 2))
X[:50, 0] = np.random.normal(loc=0.0, scale=0.3, size=50)
X[:50, 1] = np.random.normal(loc=0.0, scale=0.3, size=50)
X[50:100, 0] = np.random.normal(loc=2.0, scale=0.5, size=50)
X[50:100, 1] = np.random.normal(loc=-1.0, scale=0.2, size=50)
X[100:150, 0] = np.random.normal(loc=-1.0, scale=0.2, size=50)
X[100:150, 1] = np.random.normal(loc=2.0, scale=0.5, size=50)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(X[:, 0], X[:, 1], "bo")
ax.set_title("Исходные данные (3 кластера)")
fig.savefig(FIG / "01_blobs.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 3. Ручная реализация K-means

Зададим заведомо неверное число кластеров `M = 7` и выполним 3 итерации:
назначение точек ближайшему центроиду → пересчёт центроидов как среднего координат.
""")

code(r"""
def manual_kmeans(X, m=7, n_iter=3, seed=42):
    rng = np.random.RandomState(seed)
    centroids = rng.normal(loc=0.0, scale=1.0, size=m * 2).reshape(m, 2)
    history = [centroids.copy()]
    for _ in range(n_iter):
        labels = cdist(X, centroids).argmin(axis=1)
        new_centroids = centroids.copy()
        for j in range(m):
            if j in np.unique(labels):
                new_centroids[j] = X[labels == j].mean(axis=0)
        centroids = new_centroids
        history.append(centroids.copy())
    return history


history = manual_kmeans(X, m=7, n_iter=3)
colors = ["b", "y", "r", "c", "m", "k", "g"]

fig, axes = plt.subplots(4, 1, figsize=(6, 16))
for step, ax in enumerate(axes):
    ax.scatter(X[:, 0], X[:, 1], marker="o", c="b", s=20)
    if step > 0:
        labels = cdist(X, history[step]).argmin(axis=1)
        for j in range(7):
            mask = labels == j
            ax.scatter(X[mask, 0], X[mask, 1], marker="o",
                       c=colors[j], s=20, label=f"Cluster {j}")
            ax.scatter(history[step][j, 0], history[step][j, 1],
                       marker="*", s=180, c=colors[j], edgecolors="black")
    ax.set_title(f"Step {step}")
    if step > 0:
        ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "02_kmeans_steps.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md("""
## 4. K-means в scikit-learn: выбор числа кластеров

Сравним `inertia_` (сумму квадратов расстояний до центроидов) для k = 1…7 и
коэффициент силуэта для k = 2…7.
""")

code(r"""
inertia = []
for k in range(1, 8):
    km = KMeans(n_clusters=k, random_state=1, n_init=10).fit(X)
    inertia.append(km.inertia_)

sil = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=1, n_init=10).fit(X)
    sil[k] = silhouette_score(X, km.labels_)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(range(1, 8), inertia, marker="s")
ax1.set_xlabel("k")
ax1.set_ylabel("inertia")
ax1.set_title("Метод локтя")
ax2.plot(list(sil), list(sil.values()), marker="o", color="green")
ax2.set_xlabel("k")
ax2.set_ylabel("silhouette")
ax2.set_title("Коэффициент силуэта")
fig.savefig(FIG / "03_elbow.png", dpi=150, bbox_inches="tight")
plt.show()

R["inertia"] = [round(float(v), 2) for v in inertia]
R["silhouette_k"] = {str(k): round(float(v), 4) for k, v in sil.items()}
R["best_k"] = int(max(sil, key=sil.get))
print("Лучшее k по силуэту:", R["best_k"])
""")

md(r"""
## 5. Кластеризация рукописных цифр

Загрузим `digits` (1797 объектов, 64 признака), масштабируем признаки и уменьшим
размерность PCA до 2 для визуализации. Сравним три способа инициализации K-means:
k-means++, случайную и по главным компонентам.
""")

code(r"""
digits = load_digits()
X_digits, y_digits = digits.data, digits.target
data_scaled = scale(X_digits)
n_digits = len(np.unique(y_digits))
print("n_digits:", n_digits, "| samples:", data_scaled.shape[0],
      "| features:", data_scaled.shape[1])


def bench_kmeans(estimator, name, data):
    t0 = time.time()
    estimator.fit(data)
    return {
        "init": name,
        "time": round(time.time() - t0, 2),
        "inertia": round(estimator.inertia_, 1),
        "homo": round(homogeneity_score(y_digits, estimator.labels_), 3),
        "compl": round(completeness_score(y_digits, estimator.labels_), 3),
        "v-meas": round(v_measure_score(y_digits, estimator.labels_), 3),
        "ARI": round(adjusted_rand_score(y_digits, estimator.labels_), 3),
        "AMI": round(adjusted_mutual_info_score(y_digits, estimator.labels_), 3),
        "silhouette": round(silhouette_score(data_scaled, estimator.labels_,
                                             metric="euclidean", sample_size=300), 3),
    }


pca10 = PCA(n_components=n_digits).fit(data_scaled)
rows = [
    bench_kmeans(KMeans(init="k-means++", n_clusters=n_digits, n_init=10), "k-means++", data_scaled),
    bench_kmeans(KMeans(init="random", n_clusters=n_digits, n_init=10), "random", data_scaled),
    bench_kmeans(KMeans(init=pca10.components_, n_clusters=n_digits, n_init=1), "PCA-based", data_scaled),
]
digits_table = pd.DataFrame(rows)
R["digits"] = digits_table.to_dict(orient="records")
display(digits_table)
""")

code(r"""
reduced = PCA(n_components=2).fit_transform(data_scaled)
km2 = KMeans(init="k-means++", n_clusters=n_digits, n_init=10).fit(reduced)
R["digits_pca2_silhouette"] = round(float(silhouette_score(reduced, km2.labels_)), 4)

x_min, x_max = reduced[:, 0].min() - 1, reduced[:, 0].max() + 1
y_min, y_max = reduced[:, 1].min() - 1, reduced[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
Z = km2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(9, 8))
ax.imshow(Z, interpolation="nearest", extent=(xx.min(), xx.max(), yy.min(), yy.max()),
          cmap=plt.cm.Paired, aspect="auto", origin="lower", alpha=0.4)
ax.scatter(km2.cluster_centers_[:, 0], km2.cluster_centers_[:, 1],
           marker="x", s=180, linewidths=3, color="w", zorder=10)
ax.scatter(reduced[:, 0], reduced[:, 1], c=y_digits, cmap="tab10", s=8, alpha=0.8)
ax.set_title("K-means на digits (PCA до 2 компонент)\nцентры — белые крестики")
ax.set_xticks([])
ax.set_yticks([])
fig.savefig(FIG / "04_digits_pca.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## 6. Сравнение алгоритмов кластеризации на digits

Сравним K-means, Affinity Propagation, Spectral Clustering и Agglomerative
Clustering по метрикам ARI, AMI, Homogeneity, Completeness, V-measure, Silhouette.
""")

code(r"""
algorithms = [
    ("K-means", KMeans(n_clusters=10, random_state=1, n_init=10)),
    ("Affinity", AffinityPropagation(random_state=1)),
    ("Spectral", SpectralClustering(n_clusters=10, random_state=1, affinity="nearest_neighbors")),
    ("Agglomerative", AgglomerativeClustering(n_clusters=10)),
]

rows = []
for name, algo in algorithms:
    t0 = time.time()
    algo.fit(X_digits)
    rows.append({
        "algorithm": name,
        "time": round(time.time() - t0, 2),
        "ARI": round(adjusted_rand_score(y_digits, algo.labels_), 3),
        "AMI": round(adjusted_mutual_info_score(y_digits, algo.labels_), 3),
        "Homogeneity": round(homogeneity_score(y_digits, algo.labels_), 3),
        "Completeness": round(completeness_score(y_digits, algo.labels_), 3),
        "V-measure": round(v_measure_score(y_digits, algo.labels_), 3),
        "Silhouette": round(silhouette_score(X_digits, algo.labels_, sample_size=500), 3),
    })
algo_table = pd.DataFrame(rows)
R["algorithms"] = algo_table.to_dict(orient="records")
display(algo_table)
""")

md(r"""
## 7. Иерархическая кластеризация (дендрограмма)

Используем набор данных о зёрнах (UCI Seeds: 210 образцов, 7 признаков, 3 сорта).
Строим дендрограмму методом `linkage(method="complete")`.
""")

code(r"""
import urllib.request

seeds_path = DATA / "seeds.csv"
if not seeds_path.exists():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
    urllib.request.urlretrieve(url, seeds_path)

seeds = pd.read_csv(seeds_path, sep=r"\s+", header=None)
seeds.columns = ["area", "perimeter", "compactness", "length", "width",
                  "asymmetry", "groove", "variety"]
print("Размер набора:", seeds.shape)
display(seeds.head())

samples = seeds.drop(columns=["variety"]).values
varieties = seeds["variety"].map({1: "Kama", 2: "Rosa", 3: "Canadian"}).values
mergings = linkage(samples, method="complete")

fig, ax = plt.subplots(figsize=(14, 6))
dendrogram(mergings, labels=list(varieties), leaf_rotation=90,
           leaf_font_size=7, color_threshold=6, ax=ax)
ax.set_title("Дендрограмма для набора Seeds")
fig.savefig(FIG / "05_dendrogram.png", dpi=140, bbox_inches="tight")
plt.show()
""")

md(r"""
## 8. DBSCAN на ирисах

DBSCAN не требует задавать число кластеров, находит кластеры произвольной формы и
выделяет шум (метка −1). Подберём `eps` и `min_samples` и визуализируем результат
в проекции PCA.
""")

code(r"""
iris = load_iris()
X_iris = iris.data
pca_iris = PCA(n_components=2).fit(X_iris)
iris_2d = pca_iris.transform(X_iris)

rows = []
for eps in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    for min_samples in [3, 5]:
        db = DBSCAN(eps=eps, min_samples=min_samples).fit(X_iris)
        n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
        noise = int(np.sum(db.labels_ == -1))
        rows.append({"eps": eps, "min_samples": min_samples,
                     "clusters": n_clusters, "noise": noise})
db_table = pd.DataFrame(rows)
R["dbscan_grid"] = db_table.to_dict(orient="records")
display(db_table)
""")

code(r"""
dbscan = DBSCAN(eps=0.7, min_samples=3).fit(X_iris)
labels = dbscan.labels_
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = int(np.sum(labels == -1))
R["dbscan"] = {"eps": 0.7, "min_samples": 3, "clusters": n_clusters, "noise": n_noise,
               "ari": round(float(adjusted_rand_score(iris.target, labels)), 4)}

fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(iris_2d[:, 0], iris_2d[:, 1], c=labels, cmap="viridis",
                     marker=".", s=120, edgecolors="k", linewidths=0.2)
noise_mask = labels == -1
ax.scatter(iris_2d[noise_mask, 0], iris_2d[noise_mask, 1], c="black",
           marker="x", s=90, label="шум")
handles, _ = scatter.legend_elements()
if n_noise:
    handles = handles + [plt.Line2D([], [], marker="x", color="black", linestyle="",
                                    label="Noise")]
ax.legend(handles=handles, title="Clusters", loc="best")
ax.set_title(f"DBSCAN: {n_clusters} кластера, шум: {n_noise}")
fig.savefig(FIG / "06_dbscan.png", dpi=150, bbox_inches="tight")
plt.show()
print("ARI относительно истинных меток:", R["dbscan"]["ari"])
""")

md(r"""
## 9. Выводы

1. K-means требует заранее заданного числа кластеров; `inertia` и силуэт помогают
   выбрать k (в синтетическом примере — k = 3).
2. На digits K-means даёт ARI около 0.66; иерархические и спектральные методы
   работают лучше по ARI, но требуют больше времени.
3. DBSCAN находит кластеры произвольной формы и явно выделяет шум, но не имеет
   метода `predict` и не строит параметрическую разделяющую поверхность.
""")

code(r"""
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print("results.json сохранён")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice2.ipynb")
print("practice2.ipynb создан, ячеек:", len(cells))
