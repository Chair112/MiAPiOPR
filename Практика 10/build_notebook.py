# -*- coding: utf-8 -*-
"""Собирает ноутбук practice10.ipynb (векторные представления изображений)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 10. Векторные представления изображений

**Цель:** получить векторные представления изображений с помощью обученной
свёрточной сети ResNet50, убедиться, что близкие по смыслу изображения дают
близкие векторы, и научиться работать с этими векторами: снижать размерность
методами PCA и t-SNE, измерять косинусное сходство, искать похожие изображения
и классифицировать их без повторного обучения сети.

**Задание:**
1. Взять пять классов изображений и собрать их в один набор.
2. Пропустить каждое изображение через ResNet50 без верхнего слоя и получить
   вектор размерности 2048.
3. Снизить размерность векторов: PCA до 50 компонент, затем t-SNE до двух
   координат; изобразить набор на плоскости.
4. Проверить, группируются ли изображения одного класса.
5. Измерить косинусное сходство между векторами разных и похожих изображений.
6. Найти ближайших соседей для нескольких изображений.
7. Обучить простой линейный классификатор на векторах и оценить качество.
8. Ответить на вопросы и сформулировать выводы.

> **Отличие от методички по источнику данных.** В методичке архив Caltech-101
> скачивается с Google Диска по ссылке `drive.google.com/uc?id=1Madin3dxeX3exox5QhASGuLFR2wvsFz`. На момент выполнения работы ссылка недоступна, а
> официальные зеркала (`data.caltech.edu`, `vision.caltech.edu`) отвечают 404.
> Поэтому используется другой набор того же типа — Oxford Flowers 102
> (8189 изображений, 102 класса), который уже применялся в практике 8. Из него
> выбраны пять визуально различных классов: календула, стрелиция, мордовник,
> калла и рябчик. Все шаги методички — ResNet50, вектор 2048, PCA(50), t-SNE,
> косинусное сходство — выполняются без изменений.
>
> **Отличие по библиотеке.** В методичке используется обёртка `img2vec_keras`,
> которая ставится прямо с GitHub. Она не обновлялась несколько лет и тянет
> старые версии TensorFlow. Вместо неё тот же самый признак берётся напрямую
> из Keras: `ResNet50(include_top=False, pooling='avg')`. Это ровно тот вектор,
> который `img2vec` возвращает перед полносвязным классификатором.
""")

md(r"""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import os
import random
import time
import warnings
from pathlib import Path

os.environ.setdefault("KERAS_HOME", r"D:\ml_practices_env\data\keras")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import seaborn as sns
import tensorflow as tf
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 12

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)

FLOWERS = Path(r"D:\ml_practices_env\data\flowers102")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}

IMG_SIZE = 224          # вход ResNet50
BATCH = 32
PCA_COMPONENTS = 50
PERPLEXITY = 30

print("tensorflow:", tf.__version__, "| keras:", keras.__version__)
print("каталог данных:", FLOWERS)
""")

md(r"""
## 2. Набор данных

Oxford Flowers 102 — набор фотографий цветов: 8189 изображений, 102 класса,
метки хранятся в `imagelabels.mat` и нумеруются с единицы. Для практики взяты
пять классов, которые хорошо различимы визуально и имеют достаточно
изображений:

| Метка | Название (EN) | Русское название |
|-------|---------------|------------------|
| 5 | english marigold | календула (ноготки) |
| 8 | bird of paradise | стрелиция («райская птица») |
| 10 | globe thistle | мордовник |
| 20 | giant white arum lily | калла (белокрыльник) |
| 23 | fritillary | рябчик (фритиллярия) |

В отличие от методички, где классы урезаны, здесь берутся **все** изображения
этих пяти классов — 342 штуки. Разные классы представлены разным числом
примеров (от 45 до 91), это честнее, чем искусственно уравнивать выборку, и
позволяет проверить, что метод работает при дисбалансе.
""")

code(r"""
CLASSES = [5, 8, 10, 20, 23]
NAME_EN = {5: "english marigold", 8: "bird of paradise", 10: "globe thistle",
           20: "giant white arum lily", 23: "fritillary"}
NAME_RU = {5: "календула", 8: "стрелиция", 10: "мордовник",
           20: "калла", 23: "рябчик"}
SHORT = {5: "календула", 8: "стрелиция", 10: "мордовник",
         20: "калла", 23: "рябчик"}

mat = sio.loadmat(FLOWERS / "imagelabels.mat")
labels_all = mat["labels"].ravel()

paths, labels = [], []
for cls in CLASSES:
    ids = np.where(labels_all == cls)[0] + 1
    for idx in ids:
        path = FLOWERS / "jpg" / f"image_{idx:05d}.jpg"
        if path.exists():
            paths.append(path)
            labels.append(cls)

paths = np.array(paths)
labels = np.array(labels)

counts = pd.Series([NAME_EN[c] for c in labels]).value_counts()
print(counts.to_string())
print("всего изображений:", len(paths), "| классов:", len(np.unique(labels)))
R["dataset"] = {
    "name": "Oxford Flowers 102 (5 классов)",
    "source": "robots.ox.ac.uk / ~vgg / data / flowers / 102",
    "reason": "Caltech-101 недоступен: Google Диск и data.caltech.edu отдают 404",
    "total": int(len(paths)),
    "classes": {NAME_EN[c]: int((labels == c).sum()) for c in CLASSES},
    "image_size": IMG_SIZE,
}
""")

code(r"""
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(len(CLASSES), 5, figsize=(13, 12))
for row, cls in enumerate(CLASSES):
    idx = np.where(labels == cls)[0]
    for col, i in enumerate(rng.choice(idx, size=5, replace=False)):
        ax = axes[row, col]
        ax.imshow(keras.utils.load_img(paths[i], target_size=(160, 160)))
        ax.axis("off")
        if col == 0:
            ax.set_title(f"{cls} — {NAME_RU[cls]}", loc="left", fontsize=11)
fig.suptitle("Примеры изображений пяти классов", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "01_samples.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
## 3. Извлечение признаков сетью ResNet50

ResNet50 обучена на ImageNet — 1,2 млн фотографий и 1000 классов. Её последний
полносвязный слой выдаёт вероятности классов ImageNet, а слой перед ним —
вектор признаков размерности 2048. Этот вектор и есть компактное описание
изображения: в нём закодированы форма, текстура, цвет и другие свойства,
которые сеть сочла важными для классификации.

Мы берём ту же сеть без верхнего слоя (`include_top=False`) и с
`pooling='avg'`, то есть после всех свёрточных блоков выполняется
глобальный усредняющий пулинг. На выходе получается вектор длины 2048.
Веса не дообучаются: сеть используется как «экстрактор признаков».
""")

code(r"""
t0 = time.time()
extractor = keras.applications.ResNet50(weights="imagenet",
                                        include_top=False, pooling="avg")
extractor.trainable = False
n_params = extractor.count_params()
print("ResNet50 загружена за", round(time.time() - t0, 1), "с")
print("параметров:", f"{n_params:,}".replace(",", " "))
print("форма выхода:", extractor.output.shape)
""")

code(r"""
CACHE = FLOWERS / "resnet50_flowers5.npz"


def extract_features(file_paths, batch_size=BATCH):
    chunks = []
    for start in range(0, len(file_paths), batch_size):
        batch_paths = file_paths[start:start + batch_size]
        batch = np.stack([
            keras.utils.img_to_array(
                keras.utils.load_img(p, target_size=(IMG_SIZE, IMG_SIZE)))
            for p in batch_paths
        ])
        batch = keras.applications.resnet50.preprocess_input(batch)
        chunks.append(extractor.predict(batch, verbose=0))
        done = min(start + batch_size, len(file_paths))
        print(f"\r{done}/{len(file_paths)}", end="")
    print()
    return np.vstack(chunks).astype("float32")


cache_ok = CACHE.exists()
if cache_ok:
    cached = np.load(CACHE, allow_pickle=True)
    cache_ok = (cached["paths"].tolist() == [p.name for p in paths])

if cache_ok:
    X = cached["X"]
    print("признаки загружены из кэша:", CACHE)
else:
    t0 = time.time()
    X = extract_features(paths)
    np.savez_compressed(CACHE, X=X, paths=np.array([p.name for p in paths]))
    print("признаки посчитаны за", round(time.time() - t0, 1), "с и сохранены")

print("матрица признаков:", X.shape, X.dtype)
print("занимает памяти:", round(X.nbytes / 1024 ** 2, 1), "МБ")
norms = np.linalg.norm(X, axis=1)
print("норма вектора: min", round(norms.min(), 2), "| среднее",
      round(norms.mean(), 2), "| max", round(norms.max(), 2))
R["features"] = {
    "model": "ResNet50 (ImageNet, include_top=False, pooling='avg')",
    "params": int(n_params),
    "shape": list(X.shape),
    "norm_mean": float(norms.mean()),
    "norm_min": float(norms.min()),
    "norm_max": float(norms.max()),
}
""")

md(r"""
Каждый из 342 векторов имеет длину 2048 и состоит из неотрицательных чисел:
после ReLU и усредняющего пулинга отрицательных компонент не остаётся.
Многие компоненты равны нулю — вектор разреженный, что типично для
активаций ReLU.

## 4. Снижение размерности: PCA

2048 измерений неудобно рисовать и анализировать. Метод главных компонент
ищет направления, вдоль которых данные разбросаны сильнее всего, и
проецирует векторы на первые 50 таких направлений. Это сжимает данные
примерно в 40 раз и при этом сохраняет большую часть информации.
""")

code(r"""
pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED)
X_pca = pca.fit_transform(X)
cum_var = np.cumsum(pca.explained_variance_ratio_)

print("доля объяснённой дисперсии 50 компонентами:",
      round(float(cum_var[-1]), 4))
print("первые 10 компонент:", np.round(pca.explained_variance_ratio_[:10], 4))
print("форма после PCA:", X_pca.shape)
R["pca"] = {
    "components": PCA_COMPONENTS,
    "cumulative_variance": float(cum_var[-1]),
    "first_10": [float(v) for v in pca.explained_variance_ratio_[:10]],
    "shape": list(X_pca.shape),
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

axes[0].bar(np.arange(1, 21), pca.explained_variance_ratio_[:20],
            color="#4c72b0", alpha=0.85)
axes[0].set_title("Вклад первых 20 компонент")
axes[0].set_xlabel("номер компоненты")
axes[0].set_ylabel("доля дисперсии")

axes[1].plot(np.arange(1, PCA_COMPONENTS + 1), cum_var, marker="o",
             markersize=3, color="#c44e52")
axes[1].axhline(0.9, color="gray", linestyle="--", linewidth=1)
axes[1].axvline(PCA_COMPONENTS, color="gray", linestyle=":", linewidth=1)
axes[1].annotate(f"{cum_var[-1]:.3f}", xy=(PCA_COMPONENTS, cum_var[-1]),
                 xytext=(-55, -18), textcoords="offset points", fontsize=10)
axes[1].set_title("Накопленная объяснённая дисперсия")
axes[1].set_xlabel("число компонент")
axes[1].set_ylabel("доля дисперсии")
axes[1].set_ylim(0, 1.02)

fig.tight_layout()
fig.savefig(FIG / "02_pca_variance.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Пятьдесят компонент объясняют около трёх четвертей разброса векторов. Для
визуализации этого достаточно: оставшаяся четверть — в основном шум и мелкие
детали, которые не мешают увидеть структуру классов.

## 5. Визуализация t-SNE

t-SNE — нелинейный метод, который старается сохранить соседство точек: если
два вектора были близки в 50-мерном пространстве, они останутся близки и на
плоскости. В отличие от PCA, t-SNE не ищет глобальные направления, а
«раскладывает» точки так, чтобы локальные группы читались.

В старой версии scikit-learn параметр назывался `n_iter`. В актуальной
версии он переименован в `max_iter`, а инициализация по умолчанию сменилась
на PCA-инициализацию. Используем современный вариант:
`TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=3000)`.
""")

code(r"""
t0 = time.time()
tsne = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca",
            learning_rate="auto", max_iter=3000, random_state=SEED)
T = tsne.fit_transform(X_pca)
T_scaled = StandardScaler().fit_transform(T)
print("t-SNE выполнена за", round(time.time() - t0, 1), "с")
print("KL-дивергенция:", round(float(tsne.kl_divergence_), 4))

R["tsne"] = {
    "perplexity": PERPLEXITY,
    "max_iter": 3000,
    "kl_divergence": float(tsne.kl_divergence_),
    "time_s": round(time.time() - t0, 1),
}
""")

code(r"""
palette = dict(zip(CLASSES, ["#d1495b", "#edae49", "#00798c", "#30638e", "#8f5d9b"]))

fig, ax = plt.subplots(figsize=(10, 8))
for cls in CLASSES:
    mask = labels == cls
    ax.scatter(T_scaled[mask, 0], T_scaled[mask, 1], s=26, alpha=0.85,
               color=palette[cls], label=f"{cls} — {NAME_RU[cls]}",
               edgecolor="white", linewidth=0.4)
ax.set_title("t-SNE векторов ResNet50: точки окрашены по классам")
ax.set_xlabel("координата 1")
ax.set_ylabel("координата 2")
ax.legend(loc="best", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "03_tsne_classes.png", dpi=130, bbox_inches="tight")
plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(12, 10))


def add_thumbnail(ax, image_path, x, y, zoom=0.40):
    image = keras.utils.load_img(image_path, target_size=(56, 56))
    ab = AnnotationBbox(OffsetImage(np.array(image), zoom=zoom), (x, y),
                        xycoords="data", frameon=False)
    ax.add_artist(ab)
    return ab


for i, path in enumerate(paths):
    add_thumbnail(ax, path, T_scaled[i, 0], T_scaled[i, 1])

ax.update_datalim(T_scaled)
ax.autoscale(enable=True, axis="both", tight=True)
ax.set_title("t-SNE с настоящими изображениями вместо точек")
ax.set_xticks([])
ax.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "04_tsne_images.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
На рисунке видно, что изображения одного класса собираются в отдельные
области, хотя границы местами размыты: мордовник и калла распадаются на
несколько подгрупп, потому что сняты в разных ракурсах и при разном свете.
Это нормально: t-SNE отражает не только класс, но и условия съёмки.

## 6. Косинусное сходство

Для векторов признаков удобно косинусное сходство — косинус угла между
векторами. Оно не зависит от длины вектора и лежит в диапазоне от 0 до 1
(все компоненты неотрицательны). Чем ближе значение к единице, тем похожее
изображения.
""")

code(r"""
S = cosine_similarity(X)
np.fill_diagonal(S, np.nan)

intra = S[(labels[:, None] == labels[None, :]) & ~np.isnan(S)]
inter = S[(labels[:, None] != labels[None, :]) & ~np.isnan(S)]

print("похожие (один класс):  среднее", round(float(intra.mean()), 4),
      "| медиана", round(float(np.median(intra)), 4),
      "| максимум", round(float(intra.max()), 4))
print("разные классы:         среднее", round(float(inter.mean()), 4),
      "| медиана", round(float(np.median(inter)), 4))
print("максимум между классами:", round(float(inter.max()), 4))

# Примеры «в лоб», как в методичке.
i_a = int(np.where(labels == 5)[0][0])
i_b = int(np.where(labels == 20)[0][0])
i_c = int(np.where(labels == 5)[0][1])
print("\nкалендула vs калла:      ",
      round(float(cosine_similarity(X[[i_a]], X[[i_b]])[0, 0]), 4))
print("календула vs календула:  ",
      round(float(cosine_similarity(X[[i_a]], X[[i_c]])[0, 0]), 4))
R["similarity"] = {
    "intra_mean": float(intra.mean()),
    "intra_median": float(np.median(intra)),
    "intra_max": float(intra.max()),
    "inter_mean": float(inter.mean()),
    "inter_median": float(np.median(inter)),
    "inter_max": float(inter.max()),
    "example_different": float(cosine_similarity(X[[i_a]], X[[i_b]])[0, 0]),
    "example_same": float(cosine_similarity(X[[i_a]], X[[i_c]])[0, 0]),
}
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 4.5))
bins = np.linspace(0, 1, 41)
ax.hist(inter, bins=bins, alpha=0.65, density=True, color="#4c72b0",
        label=f"разные классы (среднее {inter.mean():.3f})")
ax.hist(intra, bins=bins, alpha=0.65, density=True, color="#c44e52",
        label=f"один класс (среднее {intra.mean():.3f})")
ax.axvline(inter.mean(), color="#4c72b0", linestyle="--", linewidth=1.5)
ax.axvline(intra.mean(), color="#c44e52", linestyle="--", linewidth=1.5)
ax.set_title("Распределение косинусного сходства")
ax.set_xlabel("косинусное сходство")
ax.set_ylabel("плотность")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "05_cosine_hist.png", dpi=130, bbox_inches="tight")
plt.show()
""")

code(r"""
# Средние векторы классов и сходство между ними.
centroids = np.vstack([X[labels == cls].mean(axis=0) for cls in CLASSES])
C = cosine_similarity(centroids)

fig, ax = plt.subplots(figsize=(7.2, 6))
sns.heatmap(C, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.2, vmax=1.0,
            xticklabels=[NAME_RU[c] for c in CLASSES],
            yticklabels=[NAME_RU[c] for c in CLASSES], ax=ax,
            cbar_kws={"label": "косинусное сходство"})
ax.set_title("Сходство средних векторов классов")
fig.tight_layout()
fig.savefig(FIG / "06_class_similarity.png", dpi=130, bbox_inches="tight")
plt.show()

R["class_similarity"] = {
    NAME_RU[c]: {NAME_RU[d]: round(float(C[i, j]), 4)
                 for j, d in enumerate(CLASSES)}
    for i, c in enumerate(CLASSES)
}
""")

md(r"""
Даже между разными классами среднее сходство заметно выше нуля: у всех
цветов есть лепестки, стебли и листья, поэтому векторы похожи «в целом».
Но внутриклассовое сходство заметно выше межклассового, а самые похожие
пары классов — те, что и правда близки по форме и цвету.

## 7. Поиск похожих изображений

Если векторы описывают содержание, то поиск похожих изображений сводится к
сортировке по косинусному сходству. Проверим это: возьмём несколько
изображений и покажем пять ближайших соседей каждого.
""")

code(r"""
def nearest(path_index, k=5):
    order = np.argsort(-S[path_index])
    order = [i for i in order if i != path_index][:k]
    return order


query_indices = [int(np.where(labels == cls)[0][3]) for cls in CLASSES[:3]]
for q in query_indices:
    nb = nearest(q)
    hits = sum(labels[i] == labels[q] for i in nb)
    print(f"запрос {paths[q].name} ({NAME_RU[labels[q]]}): "
          f"соседи {[NAME_RU[labels[i]] for i in nb]}, совпало {hits}/5")

precisions = []
for q in range(len(paths)):
    nb = nearest(q)
    precisions.append(np.mean([labels[i] == labels[q] for i in nb]))
precision_at_5 = float(np.mean(precisions))
print("\nprecision@5 по всем изображениям:", round(precision_at_5, 4))
R["retrieval"] = {"precision_at_5": precision_at_5}
""")

code(r"""
fig, axes = plt.subplots(len(query_indices), 6, figsize=(15, 3.1 * len(query_indices)))
for row, q in enumerate(query_indices):
    ax = axes[row, 0]
    ax.imshow(keras.utils.load_img(paths[q], target_size=(160, 160)))
    ax.set_title(f"запрос: {NAME_RU[labels[q]]}", fontsize=10, color="#b30000")
    ax.set_xticks([])
    ax.set_yticks([])
    for col, i in enumerate(nearest(q), start=1):
        ax = axes[row, col]
        ax.imshow(keras.utils.load_img(paths[i], target_size=(160, 160)))
        sim = S[q, i]
        color = "#1a7f37" if labels[i] == labels[q] else "#b30000"
        ax.set_title(f"{NAME_RU[labels[i]]}\n{sim:.3f}", fontsize=9, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("Пять ближайших соседей по косинусному сходству", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "07_neighbors.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Зелёным подписаны соседи того же класса, красным — другого. Большинство
соседей совпадает по классу: сеть действительно кодирует содержание, а не
случайные особенности файла.

## 8. Классификация по векторам

Векторы можно использовать как готовые признаки для обычного
классификатора. Обучим логистическую регрессию двумя способами: на полных
векторах длины 2048 (со стандартизацией) и на 50 главных компонентах.
Разобьём данные на обучение и проверку стратифицированно, чтобы все классы
попали в обе части в нужной пропорции.

Пять выбранных классов сильно различаются, поэтому на полных данных задача
может оказаться слишком простой. Чтобы увидеть, где проходит предел, обучим
ту же модель на 5, 10 и 20 изображениях каждого класса и посмотрим, как
меняется accuracy. Каждый вариант повторяется пять раз с разными случайными
подвыборками.
""")

code(r"""
idx_train, idx_test = train_test_split(
    np.arange(len(paths)), test_size=0.3, stratify=labels, random_state=SEED)
y_train, y_test = labels[idx_train], labels[idx_test]

clf_raw = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, C=1.0))
clf_raw.fit(X[idx_train], y_train)
pred_raw = clf_raw.predict(X[idx_test])

clf_pca = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, C=1.0))
clf_pca.fit(X_pca[idx_train], y_train)
pred_pca = clf_pca.predict(X_pca[idx_test])

acc_raw = accuracy_score(y_test, pred_raw)
acc_pca = accuracy_score(y_test, pred_pca)
print(f"логистическая регрессия на 2048 признаках: accuracy {acc_raw:.4f}")
print(f"логистическая регрессия на 50 компонентах:  accuracy {acc_pca:.4f}")
print(f"обучение {len(idx_train)}, проверка {len(idx_test)}")

cv = cross_val_score(make_pipeline(StandardScaler(),
                                   LogisticRegression(max_iter=3000)),
                     X, labels, cv=StratifiedKFold(5, shuffle=True,
                                                   random_state=SEED))
print("5-кратная кросс-валидация на 2048 признаках:",
      np.round(cv, 4), "| среднее", round(float(cv.mean()), 4))

R["classifier"] = {
    "train": int(len(idx_train)),
    "test": int(len(idx_test)),
    "acc_2048": float(acc_raw),
    "acc_pca50": float(acc_pca),
    "macro_f1_2048": float(f1_score(y_test, pred_raw, average="macro")),
    "macro_f1_pca50": float(f1_score(y_test, pred_pca, average="macro")),
    "cv_mean": float(cv.mean()),
    "cv_folds": [float(v) for v in cv],
}
""")

code(r"""
# Насколько хорошо векторы работают при малом числе обучающих примеров.
def stratified_subset(indices, n_per_class, generator):
    chosen = []
    for cls in CLASSES:
        pool = indices[labels[indices] == cls]
        chosen.extend(generator.choice(pool, size=min(n_per_class, len(pool)),
                                       replace=False))
    return np.array(chosen)


SIZES = [5, 10, 20]
REPEATS = 5
curve = {"2048": {}, "pca50": {}}

for n in SIZES:
    for name, data in (("2048", X), ("pca50", X_pca)):
        scores_n = []
        for rep in range(REPEATS):
            generator = np.random.default_rng(SEED + rep)
            subset = stratified_subset(idx_train, n, generator)
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=3000, C=1.0))
            clf.fit(data[subset], labels[subset])
            scores_n.append(accuracy_score(y_test, clf.predict(data[idx_test])))
        curve[name][n] = scores_n
        print(f"{name:6s} | {n:2d} на класс: среднее {np.mean(scores_n):.4f} "
              f"± {np.std(scores_n):.4f}")

curve["2048"]["all"] = [acc_raw]
curve["pca50"]["all"] = [acc_pca]
print(f"2048   | все данные: {acc_raw:.4f}")
print(f"pca50  | все данные: {acc_pca:.4f}")

# Модель на 5 изображениях каждого класса в 50 компонентах PCA — для матрицы
# ошибок: именно здесь сжатие размерности начинает сказываться.
generator = np.random.default_rng(SEED)
subset5 = stratified_subset(idx_train, 5, generator)
clf5 = make_pipeline(StandardScaler(),
                     LogisticRegression(max_iter=3000, C=1.0))
clf5.fit(X_pca[subset5], labels[subset5])
pred5 = clf5.predict(X_pca[idx_test])
acc5 = accuracy_score(y_test, pred5)
print("\nPCA(50), 5 изображений на класс: accuracy", round(acc5, 4))

R["learning_curve"] = {
    key: {str(n): [float(v) for v in vals] for n, vals in sub.items()}
    for key, sub in curve.items()
}
R["classifier"]["acc_pca50_5_per_class"] = float(acc5)
""")

code(r"""
cm = confusion_matrix(y_test, pred5, labels=CLASSES)

print("Отчёт по классам, PCA(50), 5 изображений каждого класса:")
print(classification_report(y_test, pred5,
                            target_names=[NAME_RU[c] for c in CLASSES],
                            digits=3))

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

positions = np.arange(len(SIZES) + 1)
for key, label, color in (("2048", "векторы 2048", "#4c72b0"),
                          ("pca50", "50 компонент PCA", "#55a868")):
    means = [np.mean(curve[key][n]) for n in SIZES] + [curve[key]["all"][0]]
    stds = [np.std(curve[key][n]) for n in SIZES] + [0.0]
    axes[0].errorbar(positions, means, yerr=stds, marker="o", capsize=4,
                     linewidth=2, color=color, label=label)
axes[0].set_xticks(positions)
axes[0].set_xticklabels([str(n) for n in SIZES] + ["все\n(239)"])
axes[0].set_xlabel("обучающих изображений на класс")
axes[0].set_ylabel("accuracy на проверке")
axes[0].set_ylim(0.3, 1.03)
axes[0].set_title("Зависимость качества от объёма обучения")
axes[0].legend(loc="lower right")

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=[NAME_RU[c] for c in CLASSES],
            yticklabels=[NAME_RU[c] for c in CLASSES], ax=axes[1])
axes[1].set_title("Матрица ошибок, PCA(50), 5 на класс")
axes[1].set_xlabel("предсказано")
axes[1].set_ylabel("истинно")

fig.tight_layout()
fig.savefig(FIG / "08_classifier.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
## 9. Итоги

Соберём ключевые числа в один файл, чтобы отчёт и ноутбук ссылались на одни
и те же значения.
""")

code(r"""
R["classes"] = [{"label": int(c), "en": NAME_EN[c], "ru": NAME_RU[c],
                 "count": int((labels == c).sum())} for c in CLASSES]
R["figures"] = sorted(p.name for p in FIG.glob("*.png"))
R["notes"] = [
    "Caltech-101 недоступен (Google Диск и data.caltech.edu отдают 404), поэтому взят Oxford Flowers 102 и пять классов из него.",
    "img2vec_keras не используется: вектор берётся напрямую из Keras ResNet50(include_top=False, pooling='avg').",
    "t-SNE: n_iter заменён на max_iter, добавлена инициализация init='pca'.",
    "Использованы все изображения выбранных классов (342), поэтому классы разного размера.",
]
Path("results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2),
                                encoding="utf-8")
print("results.json сохранён, рисунков:", len(R["figures"]))
print(json.dumps(R["classifier"], ensure_ascii=False, indent=2))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, "practice10.ipynb")
print("practice10.ipynb создан, ячеек:", len(cells))
