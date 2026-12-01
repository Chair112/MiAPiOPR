# -*- coding: utf-8 -*-
"""Собирает ноутбук practice3.ipynb (PCA, t-SNE, ICA)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 3. Матричные разложения и уменьшение размерности

**Цель:** разобраться в методе главных компонент (PCA), самостоятельно вычислить
главные компоненты через матрицу ковариации, применить PCA и t-SNE к данным,
познакомиться с анализом независимых компонент (ICA) и сравнить ICA с PCA.

**Задание:**
1. Воспроизвести ручной расчёт главных компонент для двумерных данных и
   восстановить исходную точку по одной компоненте.
2. Сравнить ручной расчёт с `sklearn.decomposition.PCA`.
3. Применить PCA к ирисам и к рукописным цифрам, включая классификацию и
   выбор числа компонент по объяснённой дисперсии.
4. Построить проекцию t-SNE и сравнить её с PCA.
5. Разделить смесь трёх сигналов методом FastICA.
6. Назвать три отличия ICA от PCA.
""")

md("""
## Исправления устаревшего кода методички

При переносе примеров пришлось исправить несколько мест, которые не работают
в актуальных версиях библиотек:

| Было в методичке | Стало | Причина |
|---|---|---|
| `np.float` | `float` | удалён в NumPy 2.0 |
| `Axes3D(fig, rect=...)` | `fig.add_axes(..., projection="3d")` | старый API удалён |
| `plt.cm.get_cmap(...)` | `plt.get_cmap(...)` | удалено в Matplotlib 3.9 |
| `Xcentered = (X[0] - ..., X[1] - ...)` | `np.vstack([...])` | кортеж неудобен и ломает `.T` |
| `PCA(n_components=1)` с комментарием «двумя» | комментарий исправлен | несоответствие кода и текста |
""")

md("""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA, FastICA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}

import sklearn
print("numpy:", np.__version__, "| scikit-learn:", sklearn.__version__)
""")

md(r"""
## 2. Ручной расчёт главных компонент

Генерируем двумерные данные $x = 1..10$, $y = 2x + $ шум. Находим среднее,
центрируем данные, считаем матрицу ковариации, её собственные числа и векторы.
Главная компонента — собственный вектор с наибольшим собственным числом.
""")

code(r"""
np.random.seed(0)
x = np.arange(1, 11)
y = 2 * x + np.random.randn(10) * 2
X = np.vstack((x, y))

mean = (x.mean(), y.mean())
Xc = np.vstack((x - x.mean(), y - y.mean()))          # центрирование
covmat = np.cov(Xc)                                    # матрица ковариации
print("Mean vector:", mean)
print("Covariance matrix:\n", covmat)
print("Variance of X:", covmat[0, 0])
print("Variance of Y:", covmat[1, 1])
print("Covariance X and Y:", covmat[0, 1])

num, vecs = np.linalg.eigh(covmat)                     # eigh: матрица симметрична
order = np.argsort(-num)                               # по убыванию собственных чисел
vecs, num = vecs[:, order], num[order]
print("Eigen numbers:", num)
print("Eigen vectors:\n", vecs)

v = vecs[:, 0]                                         # первая главная компонента
Xproj = np.dot(v, Xc)                                  # проекции на неё
print("Projections:", np.round(Xproj, 3))
R["manual"] = {
    "mean": [round(float(m), 4) for m in mean],
    "cov": [[round(float(vv), 4) for vv in row] for row in covmat],
    "eigenvalues": [round(float(n), 4) for n in num],
    "eigenvectors": [[round(float(vv), 4) for vv in row] for row in vecs.T],
    "explained_variance_ratio_first": round(float(num[0] / num.sum()), 4),
}
""")

md(r"""
### 2.1. Восстановление точки по одной компоненте

Точка восстанавливается как `Xproj[n] * v + mean`. Сравним восстановление с
исходным вектором для точки `n = 9`.
""")

code(r"""
n = 9
Xrestored = Xproj[n] * v + np.array(mean)
print("Restored:", Xrestored)
print("Original:", X[:, n])
err = float(np.linalg.norm(Xrestored - X[:, n]))
print("Ошибка восстановления (евклидово расстояние):", round(err, 4))
R["restore"] = {
    "index": n,
    "original": [round(float(t), 4) for t in X[:, n]],
    "restored": [round(float(t), 4) for t in Xrestored],
    "error": round(err, 4),
}
""")

md(r"""
### 2.2. Геометрическая иллюстрация

Покажем точки, первую главную компоненту и проекции точек на неё — это
повторяет рисунок из методички.
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(Xc[0], Xc[1], c="b", s=40, zorder=3, label="центрированные точки")
scale = np.sqrt(num[0]) * 1.15
ax.annotate("", xy=(v[0] * scale, v[1] * scale), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="m", lw=2))
ax.annotate("", xy=(-v[0] * scale, -v[1] * scale), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="m", lw=2))
for i in range(Xc.shape[1]):
    point = Xc[:, i]
    proj = Xproj[i] * v
    ax.plot([point[0], proj[0]], [point[1], proj[1]], "r-", lw=0.9, alpha=0.7)
    ax.scatter(proj[0], proj[1], c="r", s=16, zorder=4)
ax.axhline(0, color="gray", lw=0.6)
ax.axvline(0, color="gray", lw=0.6)
ax.set_title("Первая главная компонента и проекции точек")
ax.set_xlabel("x (центрированное)")
ax.set_ylabel("y (центрированное)")
ax.legend(loc="upper left")
fig.savefig(FIG / "01_pca_projection.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 3. PCA в scikit-learn

Сравним ручной расчёт с `PCA(n_components=1)`: среднее, компоненты и долю
объяснённой дисперсии. Знак компоненты может отличаться — это нормально,
направление оси произвольно.
""")

code(r"""
pca1 = PCA(n_components=1)
XPCA = pca1.fit_transform(X.T)

print("Our reduced X:\n", np.round(Xproj, 5))
print("Sklearn reduced X:\n", np.round(XPCA.ravel(), 5))
print("Mean vector:", pca1.mean_, mean)
print("Projection:", pca1.components_, v)
print("Explained variance ratio:", pca1.explained_variance_ratio_)

corr = abs(np.corrcoef(Xproj, XPCA.ravel())[0, 1])
R["sklearn"] = {
    "mean": [round(float(t), 4) for t in pca1.mean_],
    "component": [round(float(t), 4) for t in pca1.components_[0]],
    "explained_variance_ratio": round(float(pca1.explained_variance_ratio_[0]), 4),
    "corr_with_manual": round(float(corr), 6),
}
print("|corr| ручной и sklearn проекций:", round(corr, 6))
""")

md(r"""
### 3.1. Ошибка восстановления при разном числе компонент

Для двумерных данных оставим 1 и 2 компоненты и посчитаем среднюю квадратичную
ошибку восстановления. С двумя компонентами восстановление точное.
""")

code(r"""
mse = {}
for k in (1, 2):
    p = PCA(n_components=k).fit(X.T)
    rec = p.inverse_transform(p.transform(X.T))
    mse[k] = float(np.mean((rec - X.T) ** 2))
print("MSE восстановления:", {k: round(v, 6) for k, v in mse.items()})
R["reconstruction_mse"] = {str(k): round(v, 6) for k, v in mse.items()}
""")

md(r"""
## 4. PCA и классификация ирисов

Сравним неглубокое дерево решений на исходных 4 признаках и на проекции PCA.
Сначала воспроизведём единичное разбиение из методички, затем оценим
устойчивость по кросс-валидации.
""")

code(r"""
iris = load_iris()
Xi, yi = iris.data, iris.target

fig = plt.figure(figsize=(7, 6))
ax = fig.add_axes([0, 0, 0.95, 1], projection="3d", elev=48, azim=134)
for name, label in [("Setosa", 0), ("Versicolour", 1), ("Virginica", 2)]:
    ax.text3D(Xi[yi == label, 0].mean(),
              Xi[yi == label, 1].mean() + 1.5,
              Xi[yi == label, 2].mean(), name,
              horizontalalignment="center",
              bbox=dict(alpha=0.5, edgecolor="w", facecolor="w"))
y_clr = np.choose(yi, [1, 2, 0]).astype(float)
ax.scatter(Xi[:, 0], Xi[:, 1], Xi[:, 2], c=y_clr, cmap=plt.get_cmap("viridis"))
ax.set_title("Ирисы: первые три признака")
fig.savefig(FIG / "02_iris_3d.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
X_tr, X_te, y_tr, y_te = train_test_split(Xi, yi, test_size=0.3,
                                          stratify=yi, random_state=42)
tree = DecisionTreeClassifier(max_depth=2, random_state=42)
tree.fit(X_tr, y_tr)
acc_full = tree.score(X_te, y_te)

pca_iris = PCA(n_components=2).fit(X_tr)
tree_pca = DecisionTreeClassifier(max_depth=2, random_state=42)
tree_pca.fit(pca_iris.transform(X_tr), y_tr)
acc_pca = tree_pca.score(pca_iris.transform(X_te), y_te)
print(f"Accuracy без PCA: {acc_full:.5f}")
print(f"Accuracy с PCA (2 компоненты): {acc_pca:.5f}")
R["iris_split"] = {"acc_full": round(acc_full, 5), "acc_pca2": round(acc_pca, 5)}
""")

code(r"""
rows = []
for k in [1, 2, 3, 4]:
    pipe = make_pipeline(PCA(n_components=k),
                         DecisionTreeClassifier(max_depth=2, random_state=42))
    scores = cross_val_score(pipe, Xi, yi, cv=5)
    rows.append({"components": k, "cv_mean": round(scores.mean(), 4),
                 "cv_std": round(scores.std(), 4)})
sweep = pd.DataFrame(rows)
R["iris_cv"] = sweep.to_dict(orient="records")
display(sweep)

pipe_full = DecisionTreeClassifier(max_depth=2, random_state=42)
cv_full = cross_val_score(pipe_full, Xi, yi, cv=5)
R["iris_cv_full"] = {"cv_mean": round(cv_full.mean(), 4),
                     "cv_std": round(cv_full.std(), 4)}

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.errorbar(sweep["components"], sweep["cv_mean"], yerr=sweep["cv_std"],
            marker="o", capsize=4, label="PCA + дерево")
ax.axhline(cv_full.mean(), color="r", ls="--", label="4 признака + дерево")
ax.set_xlabel("Число главных компонент")
ax.set_ylabel("CV accuracy")
ax.set_title("Ирисы: качество дерева решений после PCA")
ax.legend()
fig.savefig(FIG / "03_iris_pca_accuracy.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
Посмотрим на сами компоненты и их вклад в дисперсию.
""")

code(r"""
pca_iris_full = PCA().fit(Xi)
for i, component in enumerate(pca_iris_full.components_):
    print(f"{i + 1} component: "
          f"{round(100 * pca_iris_full.explained_variance_ratio_[i], 2)}% "
          f"of initial variance")
    print(" + ".join("%.3f x %s" % (value, name)
                     for value, name in zip(component, iris.feature_names)))
R["iris_evr"] = [round(float(t), 4) for t in pca_iris_full.explained_variance_ratio_]
""")

md(r"""
## 5. Рукописные цифры: PCA и t-SNE

В наборе digits 1797 изображений 8×8 (64 признака). Покажем примеры цифр,
построим проекцию PCA на две компоненты, оценим, сколько компонент нужно для
90 % дисперсии, и сравним с t-SNE.
""")

code(r"""
digits = load_digits()
Xd, yd = digits.data, digits.target

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(Xd[i].reshape(8, 8), cmap="gray")
    ax.set_title(f"цифра {yd[i]}")
    ax.axis("off")
fig.suptitle("Примеры изображений из digits")
fig.savefig(FIG / "04_digits_examples.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
pca2 = PCA(n_components=2)
Xd_pca = pca2.fit_transform(Xd)
print("Проекция 64-мерных данных в 2D")
print("EV ratio первых двух компонент:", np.round(pca2.explained_variance_ratio_, 4))

fig, ax = plt.subplots(figsize=(9, 7))
sc = ax.scatter(Xd_pca[:, 0], Xd_pca[:, 1], c=yd, edgecolor="none", alpha=0.75,
                s=30, cmap=plt.get_cmap("nipy_spectral", 10))
ax.set_title("digits: проекция PCA")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
fig.colorbar(sc, ax=ax, ticks=range(10), label="цифра")
fig.savefig(FIG / "05_digits_pca.png", dpi=150, bbox_inches="tight")
plt.show()
R["digits"] = {
    "evr_first2": [round(float(t), 4) for t in pca2.explained_variance_ratio_],
    "silhouette_pca2": round(float(silhouette_score(Xd_pca, yd, sample_size=1000,
                                                    random_state=0)), 4),
}
""")

md(r"""
### 5.1. Сколько компонент оставить

Строим накопленную объяснённую дисперсию и находим число компонент для 90 % и
95 % дисперсии.
""")

code(r"""
pca_full = PCA().fit(Xd)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n90 = int(np.argmax(cum >= 0.90) + 1)
n95 = int(np.argmax(cum >= 0.95) + 1)
print("90% дисперсии при числом компонент:", n90)
print("95% дисперсии при числом компонент:", n95)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(np.arange(1, 65), cum, "k-o", ms=3)
ax.axvline(n90, color="b", label=f"90% → {n90} компонент")
ax.axhline(0.9, color="r", ls="--")
ax.axvline(n95, color="g", ls=":", label=f"95% → {n95} компонент")
ax.set_xlabel("Число компонент")
ax.set_ylabel("Накопленная объяснённая дисперсия")
ax.set_title("digits: выбор числа главных компонент")
ax.legend()
fig.savefig(FIG / "06_digits_variance.png", dpi=150, bbox_inches="tight")
plt.show()
R["digits"]["n90"] = n90
R["digits"]["n95"] = n95
""")

md(r"""
### 5.2. Восстановление изображений

Сравним исходные цифры с восстановлением по 4, 10, 21 и 40 компонентам и
посчитаем MSE.
""")

code(r"""
ks = [4, 10, 21, 40]
fig, axes = plt.subplots(len(ks) + 1, 6, figsize=(10, 2.1 * (len(ks) + 1)))
sample = [0, 1, 2, 3, 5, 8]
mse_by_k = {}
for j, idx in enumerate(sample):
    axes[0, j].imshow(Xd[idx].reshape(8, 8), cmap="gray")
    axes[0, j].set_title("оригинал" if j == 0 else "")
    axes[0, j].axis("off")
for row, k in enumerate(ks, start=1):
    p = PCA(n_components=k).fit(Xd)
    rec = p.inverse_transform(p.transform(Xd))
    mse_by_k[k] = float(np.mean((rec - Xd) ** 2))
    for j, idx in enumerate(sample):
        axes[row, j].imshow(rec[idx].reshape(8, 8), cmap="gray")
        axes[row, j].set_title(f"k={k}" if j == 0 else "")
        axes[row, j].axis("off")
fig.suptitle("digits: восстановление по разному числу компонент")
fig.tight_layout()
fig.savefig(FIG / "07_digits_reconstruction.png", dpi=140, bbox_inches="tight")
plt.show()
R["digits"]["mse_by_k"] = {str(k): round(v, 4) for k, v in mse_by_k.items()}
print("MSE:", {k: round(v, 4) for k, v in mse_by_k.items()})
""")

md(r"""
### 5.3. t-SNE

t-SNE — нелинейный метод, он лучше разделяет близкие классы, но работает
дольше, не имеет `transform` для новых объектов и зависит от гиперпараметров.
""")

code(r"""
t0 = time.time()
tsne = TSNE(n_components=2, random_state=17, init="pca", learning_rate="auto",
            perplexity=30)
Xd_tsne = tsne.fit_transform(Xd)
tsne_time = time.time() - t0
print(f"t-SNE: {tsne_time:.1f} c")

sil_tsne = silhouette_score(Xd_tsne, yd, sample_size=1000, random_state=0)
sil_pca = R["digits"]["silhouette_pca2"]
R["tsne"] = {"time_sec": round(tsne_time, 2),
             "silhouette": round(float(sil_tsne), 4)}

fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, emb, title in [(axes[0], Xd_pca, "PCA"),
                       (axes[1], Xd_tsne, "t-SNE")]:
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=yd, edgecolor="none", alpha=0.75,
                    s=25, cmap=plt.get_cmap("nipy_spectral", 10))
    ax.set_title(f"digits: {title}")
    fig.colorbar(sc, ax=ax, ticks=range(10), label="цифра")
fig.savefig(FIG / "08_digits_pca_vs_tsne.png", dpi=150, bbox_inches="tight")
plt.show()
print("Silhouette PCA:", sil_pca, "| t-SNE:", round(sil_tsne, 4))
""")

md(r"""
## 6. Анализ независимых компонент (ICA)

Смешаем три сигнала (синус, ступеньки, пилу) матрицей `A`, добавим шум и
попробуем восстановить источники через `FastICA`. ICA не фиксирует порядок и
знак компонент, поэтому сопоставим восстановленные компоненты с истинными по
модулю корреляции (задача о назначениях).
""")

code(r"""
from scipy import signal as sp_signal

np.random.seed(0)
n_samples = 2000
t = np.linspace(0, 8, n_samples)
s1 = np.sin(2 * t)
s2 = np.sign(np.sin(3 * t))
s3 = sp_signal.sawtooth(2 * np.pi * t)
S = np.c_[s1, s2, s3]
S += 0.2 * np.random.normal(size=S.shape)
S /= S.std(axis=0)

A = np.array([[1, 1, 1], [0.5, 2, 1.0], [1.5, 1.0, 2.0]])
Xmix = np.dot(S, A.T)

ica = FastICA(n_components=3, random_state=0, max_iter=1000)
S_ica = ica.fit_transform(Xmix)
print("Число итераций ICA:", ica.n_iter_)

fig, axes = plt.subplots(3, 1, figsize=(11, 8))
for ax, model, name in zip(axes, [Xmix, S, S_ica],
                           ["Смешанные сигналы", "Истинные источники",
                            "Восстановленные ICA"]):
    for sig, color in zip(model.T, ["red", "blue", "orange"]):
        ax.plot(t, sig, color=color, lw=0.9)
    ax.set_title(name)
    ax.set_xlim(t.min(), t.max())
fig.tight_layout()
fig.savefig(FIG / "09_ica_signals.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
def match_sources(recovered, true):
    corr = np.zeros((recovered.shape[1], true.shape[1]))
    for i in range(recovered.shape[1]):
        for j in range(true.shape[1]):
            corr[i, j] = abs(pearsonr(recovered[:, i], true[:, j])[0])
    rows, cols = linear_sum_assignment(-corr)
    return corr, [(int(r), int(c), float(corr[r, c])) for r, c in zip(rows, cols)]


corr_ica, pairs_ica = match_sources(S_ica, S)
ica_corrs = [p[2] for p in pairs_ica]
print("Сопоставление ICA (компонента, источник, |r|):")
for p in pairs_ica:
    print(f"  IC{p[0] + 1} ↔ s{p[1] + 1}: r = {p[2]:.4f}")
print("Средняя |r| ICA:", round(float(np.mean(ica_corrs)), 4))

# Для сравнения — PCA на той же смеси
S_pca = PCA(n_components=3, whiten=True).fit_transform(Xmix)
corr_pca, pairs_pca = match_sources(S_pca, S)
pca_corrs = [p[2] for p in pairs_pca]
print("Средняя |r| PCA:", round(float(np.mean(pca_corrs)), 4))
R["ica"] = {
    "n_iter": int(ica.n_iter_),
    "matched_corr": [round(float(c), 4) for c in ica_corrs],
    "mean_corr": round(float(np.mean(ica_corrs)), 4),
    "pca_matched_corr": [round(float(c), 4) for c in pca_corrs],
    "pca_mean_corr": round(float(np.mean(pca_corrs)), 4),
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(corr_ica, annot=True, fmt=".2f", cmap="Blues", ax=axes[0],
            xticklabels=["s1", "s2", "s3"], yticklabels=["IC1", "IC2", "IC3"])
axes[0].set_title("ICA: |корреляция| с источниками")
sns.heatmap(corr_pca, annot=True, fmt=".2f", cmap="Greens", ax=axes[1],
            xticklabels=["s1", "s2", "s3"], yticklabels=["PC1", "PC2", "PC3"])
axes[1].set_title("PCA: |корреляция| с источниками")
fig.tight_layout()
fig.savefig(FIG / "10_ica_vs_pca_corr.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 7. Три отличия ICA от PCA

1. **Критерий.** PCA ищет направления максимальной дисперсии и требует
   ортогональности компонент; ICA ищет статистически независимые компоненты,
   и они не обязаны быть ортогональными.
2. **Тип преобразования.** PCA — линейное ортогональное преобразование,
   обратимое по `components_`; ICA тоже линейно, но оценивает матрицу смешивания
   (`mixing_`) и разделяющую матрицу итеративно, по негауссовости.
3. **Назначение и свойства.** PCA применяют для сжатия и визуализации
   коррелированных гауссовых данных; ICA — для разделения смеси независимых
   сигналов (например, аудио). ICA не упорядочивает компоненты по дисперсии и не
   определяет их знак и порядок, а PCA упорядочивает по объяснённой дисперсии.

Дополнительно: у PCA есть `transform` для новых данных, у ICA он тоже есть, но
результат зависит от итеративной сходимости и начального приближения.
""")

md(r"""
## 8. Выводы
""")

code(r"""
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print("results.json сохранён")
""")

md(r"""
- Ручной расчёт PCA полностью совпал со sklearn с точностью до знака
  компоненты: проекции коррелируют с |r| ≈ 1.
- Одной главной компоненты достаточно для почти точного восстановления
  двумерных данных, потому что они почти лежат на прямой.
- На ирисах две главные компоненты объясняют более 97 % дисперсии, а качество
  неглубокого дерева после PCA не хуже, чем на исходных признаках.
- Для digits 90 % дисперсии достигается примерно на 21 компоненте из 64;
  t-SNE даёт визуально более разделимые кластеры (выше silhouette), но требует
  десятки секунд и не обобщается на новые точки.
- FastICA восстанавливает три источника с высокой корреляцией, хотя порядок и
  знак компонент произвольны; PCA на той же смеси разделяет сигналы хуже.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice3.ipynb")
print("practice3.ipynb создан, ячеек:", len(cells))
