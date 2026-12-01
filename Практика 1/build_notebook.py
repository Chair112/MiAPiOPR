# -*- coding: utf-8 -*-
"""Собирает ноутбук practice1.ipynb (практика 1: стекинг и голосование)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 1. Ансамбли: стекинг и голосование

**Цель:** изучить ансамблевые методы `StackingClassifier` / `VotingClassifier`, научиться
интерпретировать финальную модель стекинга и исследовать влияние параметров.

**Задание (из методички):**
1. Воспроизвести пример с разделяющей поверхностью (`Div_plate`), исправив ошибку
   `sns.scatterplot(...)`.
2. Посмотреть на коэффициенты логистической регрессии финальной модели стекинга и
   определить, результаты какого классификатора из ансамбля более важны.
3. Попробовать другие данные, другие модели и другие параметры моделей.
""")

md("""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 17
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)
RESULTS = {}

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 130)
pd.set_option("display.max_columns", 20)

# scikit-learn 1.9 предупреждает об устаревании SVC(probability=True);
# параметр ещё работает, поэтому предупреждение скрываем, чтобы не засорять вывод.
warnings.filterwarnings("ignore", message=".*probability.*deprecated.*")

import sklearn, seaborn
print("numpy:", np.__version__)
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("seaborn:", seaborn.__version__)
""")

md("""
## 2. Генерация данных

Используется `make_classification`: 10 000 объектов, 2 признака, 2 класса,
`flip_y=0.2` — доля объектов с «перевёрнутой» меткой (шум 20 %), `class_sep=2`.
""")

code(r"""
def make_data(flip_level=0.2, class_sep=2.0, n_samples=10000, random_state=RANDOM_STATE):
    X, y = make_classification(
        n_samples=n_samples, n_features=2, n_informative=2, n_redundant=0,
        n_repeated=0, n_classes=2, n_clusters_per_class=1,
        class_sep=class_sep, flip_y=flip_level, weights=[0.5, 0.5],
        random_state=random_state,
    )
    return train_test_split(X, y, test_size=0.33, random_state=42)


X_train, X_test, y_train, y_test = make_data()
print("X_train:", X_train.shape, "| X_test:", X_test.shape)
print("доля класса 1 в обучении: %.3f" % y_train.mean())

fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(x=X_train[:, 0], y=X_train[:, 1], hue=y_train,
                palette="deep", s=25, ax=ax)
ax.set_title("Обучающая выборка (шум 20 %)")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
fig.savefig(FIG_DIR / "01_data.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 3. Ошибка в методичке и её исправление

В методичке вызов

```python
sns.scatterplot(X_train[:, 0], X_train[:, 1], hue=y_train, ax=ax1)
```

приводит к ошибке: начиная с seaborn 0.12 позиционные аргументы `x`, `y` запрещены,
их нужно передавать по имени. Проверим это и исправим вызов.
""")

code(r"""
# Воспроизводим ошибку из методички
try:
    sns.scatterplot(X_train[:, 0], X_train[:, 1], hue=y_train)
except TypeError as exc:
    print("TypeError:", exc)

# Исправленный вызов: x и y переданы по имени
fig, ax = plt.subplots(figsize=(6, 4))
sns.scatterplot(x=X_train[:, 0], y=X_train[:, 1], hue=y_train, ax=ax, s=20)
ax.set_title("Исправленный вызов sns.scatterplot(x=..., y=...)")
fig.savefig(FIG_DIR / "02_fixed_scatter.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 4. Функция `Div_plate` (исправленная)

Функция генерирует данные, обучает переданный классификатор, считает accuracy и
рисует данные с разделяющей поверхностью и ошибками классификации.
""")

code(r"""
def div_plate(clf, flip_level=0.2, title="", save=None):
    X_train, X_test, y_train, y_test = make_data(flip_level=flip_level)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    sns.scatterplot(x=X_train[:, 0], y=X_train[:, 1], hue=y_train,
                    palette="deep", s=25, ax=ax1)
    sns.scatterplot(x=X_test[:, 0], y=X_test[:, 1], hue=y_test, legend=False,
                    palette="deep", marker="+", s=45, ax=ax1)
    ax1.set_title("Данные (● — обучение, + — тест)")

    x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
    y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax2.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5],
                 colors=["#4c72b0", "#dd8452"], alpha=0.25)
    ax2.contour(xx, yy, Z, levels=[0.5], colors="k", linewidths=0.6)

    correct = y_pred == y_test
    sns.scatterplot(x=X_test[correct, 0], y=X_test[correct, 1],
                    hue=y_test[correct], palette="deep", legend=False,
                    s=30, ax=ax2)
    sns.scatterplot(x=X_test[~correct, 0], y=X_test[~correct, 1],
                    color="red", marker="+", s=80, ax=ax2, label="ошибки")
    ax2.set_title(f"{title} | accuracy = {acc:.4f}")
    ax2.legend(loc="upper right")

    if save:
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight")
    plt.show()
    return acc
""")

md("""
## 5. Базовые (одиночные) модели

Сравним качество моделей, которые затем войдут в ансамбль, и случайного леса.
""")

code(r"""
def make_base_models():
    return {
        "SVC": SVC(probability=True, random_state=RANDOM_STATE),
        "LogReg": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    }


base_models = make_base_models()
base_acc = {}
for name, model in base_models.items():
    model.fit(X_train, y_train)
    base_acc[name] = accuracy_score(y_test, model.predict(X_test))

rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
rf.fit(X_train, y_train)
base_acc["RandomForest"] = accuracy_score(y_test, rf.predict(X_test))

base_table = pd.DataFrame({"модель": list(base_acc), "accuracy": list(base_acc.values())})
base_table["accuracy"] = base_table["accuracy"].round(4)
RESULTS["base_accuracy"] = base_table.to_dict(orient="records")
display(base_table)
""")

md("""
## 6. Стекинг (`StackingClassifier`)

Базовая логистическая регрессия обучается на out-of-fold предсказаниях трёх моделей
(SVC, логистическая регрессия, дерево решений), объединяя их результаты.
""")

code(r"""
stack = StackingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    passthrough=False,
    n_jobs=-1,
)
acc_stack = div_plate(stack, flip_level=0.2, title="Стекинг (LR + SVC + Tree)",
                      save="03_stacking.png")
print(f"Accuracy стекинга: {acc_stack:.4f}")
print("Базовая модель стекинга:", type(stack.final_estimator_).__name__)
print("Число признаков на входе финальной модели:",
      stack.final_estimator_.coef_.shape)
RESULTS["stack_accuracy"] = acc_stack
""")

md(r"""
## 7. Коэффициенты финальной модели

В бинарной задаче каждая базовая модель даёт один столбец out-of-fold предсказания,
поэтому у финальной логистической регрессии три коэффициента. Чем больше модуль
коэффициента, тем сильнее соответствующая модель влияет на итоговое решение.
""")

code(r"""
coef = pd.Series(stack.final_estimator_.coef_.ravel(),
                 index=[name for name, _ in stack.estimators],
                 name="коэффициент")
coef_table = pd.DataFrame({
    "модель": coef.index,
    "коэффициент": coef.values.round(4),
    "|коэффициент|": np.abs(coef.values).round(4),
}).sort_values("|коэффициент|", ascending=False)
RESULTS["coef"] = coef_table.to_dict(orient="records")
RESULTS["most_important"] = coef_table.iloc[0]["модель"]
RESULTS["intercept"] = float(stack.final_estimator_.intercept_[0])
display(coef_table)

fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#c44e52" if v < 0 else "#4c72b0" for v in coef.values]
ax.bar(coef.index, coef.values, color=colors)
ax.axhline(0, color="k", linewidth=0.8)
ax.set_ylabel("коэффициент финальной логистической регрессии")
ax.set_title("Вклад базовых моделей в решение стекинга")
for i, v in enumerate(coef.values):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top")
fig.savefig(FIG_DIR / "04_stacking_coef.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## 8. Голосование (`VotingClassifier`)

В отличие от стекинга, финальная модель здесь — процедура голосования.
Сравним «мягкое» (по вероятностям) и «жёсткое» (по меткам классов) голосование.
""")

code(r"""
voting_soft = VotingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    voting="soft", n_jobs=-1)
acc_voting_soft = div_plate(voting_soft, 0.2, "Voting (soft)", "05_voting_soft.png")

voting_hard = VotingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    voting="hard", n_jobs=-1)
acc_voting_hard = div_plate(voting_hard, 0.2, "Voting (hard)", "06_voting_hard.png")

RESULTS["voting"] = {"soft": acc_voting_soft, "hard": acc_voting_hard}
print(f"Voting soft: {acc_voting_soft:.4f}; hard: {acc_voting_hard:.4f}")
""")

md(r"""
## 9. Влияние уровня шума

Проверим устойчивость ансамблей при разных значениях `flip_y`
(0, 0.05, 0.1, 0.2, 0.3, 0.4).
""")

code(r"""
flip_levels = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
noise_rows = []
for flip in flip_levels:
    Xtr, Xte, ytr, yte = make_data(flip_level=flip)
    row = {"flip_y": flip}
    for name, model in make_base_models().items():
        model.fit(Xtr, ytr)
        row[name] = accuracy_score(yte, model.predict(Xte))
    st = StackingClassifier(
        estimators=[(n, clone(m)) for n, m in make_base_models().items()],
        final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=-1)
    st.fit(Xtr, ytr)
    row["Stacking"] = accuracy_score(yte, st.predict(Xte))
    vt = VotingClassifier(
        estimators=[(n, clone(m)) for n, m in make_base_models().items()],
        voting="soft", n_jobs=-1)
    vt.fit(Xtr, ytr)
    row["Voting_soft"] = accuracy_score(yte, vt.predict(Xte))
    noise_rows.append(row)
    print(f"flip_y={flip:.2f}: готово")

noise_table = pd.DataFrame(noise_rows).round(4)
RESULTS["noise"] = noise_table.to_dict(orient="records")
display(noise_table)

fig, ax = plt.subplots(figsize=(8, 5))
for col in ["SVC", "LogReg", "Tree", "Stacking", "Voting_soft"]:
    ax.plot(noise_table["flip_y"], noise_table[col], marker="o", label=col)
ax.set_xlabel("flip_y — доля шума в метках")
ax.set_ylabel("accuracy на тесте")
ax.set_title("Устойчивость моделей и ансамблей к шуму")
ax.legend()
fig.savefig(FIG_DIR / "07_noise.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
### 9.1. Устойчивость на разных выборках

Один тестовый набор может дать случайное преимущество. Повторим эксперимент на пяти
разных выборках (разные `random_state`, по 3000 объектов) и сравним среднее и
стандартное отклонение accuracy.
""")

code(r"""
seeds = [1, 2, 3, 4, 5]
stab = {name: [] for name in ["SVC", "LogReg", "Tree", "Stacking", "Voting_soft"]}
for seed in seeds:
    Xtr, Xte, ytr, yte = make_data(flip_level=0.2, n_samples=3000, random_state=seed)
    for name, model in make_base_models().items():
        model.fit(Xtr, ytr)
        stab[name].append(accuracy_score(yte, model.predict(Xte)))
    st = StackingClassifier(
        estimators=[(n, clone(m)) for n, m in make_base_models().items()],
        final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=-1)
    st.fit(Xtr, ytr)
    stab["Stacking"].append(accuracy_score(yte, st.predict(Xte)))
    vt = VotingClassifier(
        estimators=[(n, clone(m)) for n, m in make_base_models().items()],
        voting="soft", n_jobs=-1)
    vt.fit(Xtr, ytr)
    stab["Voting_soft"].append(accuracy_score(yte, vt.predict(Xte)))

stab_table = pd.DataFrame({
    "модель": list(stab),
    "mean_accuracy": [np.mean(v) for v in stab.values()],
    "std": [np.std(v) for v in stab.values()],
}).round(4)
RESULTS["stability"] = stab_table.to_dict(orient="records")
display(stab_table)
""")

md(r"""
## 10. Другие параметры: `passthrough` и финальная модель

- `passthrough=True` — финальная модель получает не только предсказания базовых
  моделей, но и исходные признаки;
- в качестве финальной модели попробуем дерево решений;
- сравним разные значения `cv`.
""")

code(r"""
variants = {}
variants["cv=5"] = StackingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=-1)
variants["cv=5, passthrough"] = StackingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    final_estimator=LogisticRegression(max_iter=1000), cv=5,
    passthrough=True, n_jobs=-1)
variants["cv=3"] = StackingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    final_estimator=LogisticRegression(max_iter=1000), cv=3, n_jobs=-1)
variants["final=Tree"] = StackingClassifier(
    estimators=[(n, clone(m)) for n, m in make_base_models().items()],
    final_estimator=DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
    cv=5, n_jobs=-1)

variant_rows = []
for name, model in variants.items():
    model.fit(X_train, y_train)
    variant_rows.append({
        "вариант": name,
        "accuracy": round(accuracy_score(y_test, model.predict(X_test)), 4),
    })
variant_table = pd.DataFrame(variant_rows)
RESULTS["variants"] = variant_table.to_dict(orient="records")
display(variant_table)

# Сохраняем все числовые результаты для отчёта
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("results.json сохранён")
""")

md(r"""
## 11. Выводы

1. Ошибка из методички вызвана изменением API seaborn: `x` и `y` теперь нужно
   передавать по имени.
2. Стекинг объединяет out-of-fold предсказания базовых моделей; коэффициенты
   финальной логистической регрессии показывают вклад каждой модели (в данном
   эксперименте наибольший вес у дерева решений).
3. На простых двумерных данных с сильным шумом в метках ансамбли и лучшая одиночная
   модель показывают близкое качество; преимущество ансамблей проявляется в
   стабильности результата на разных выборках.
4. `passthrough` и выбор финальной модели на этом наборе почти не меняют accuracy:
   данные линейно разделимы, и все варианты выходят на один уровень качества.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice1.ipynb")
print("practice1.ipynb создан, ячеек:", len(cells))
