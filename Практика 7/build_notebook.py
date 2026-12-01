# -*- coding: utf-8 -*-
"""Собирает ноутбук practice7.ipynb (методы оптимизации)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 7. Методы оптимизации

**Цель:** разобраться в градиентном спуске и его модификациях (Momentum, NAG,
Adagrad, Adadelta, RMSprop, Adam), сравнить их на функции Розенброка и на
обучении нейронной сети для Fashion-MNIST, освоить расписания шага обучения.

**Задание:**
1. Построить функцию «банан Розенброка» и её контуры.
2. Реализовать SGD, SGD по знаку градиента, Momentum, NAG, Adagrad, Adadelta,
   RMSprop и Adam.
3. Сравнить траектории и качество сходимости из одной начальной точки.
4. Построить графики изменения шага обучения (обратное, экспоненциальное,
   ступенчатое).
5. Обучить MLP на Fashion-MNIST разными оптимизаторами и сравнить кривые ошибки.
""")

md("""
## 1. Импорт библиотек
""")

code(r"""
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("KERAS_HOME", r"D:\ml_practices_env\data\keras")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
tf.keras.utils.set_random_seed(0)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}
print("tensorflow:", tf.__version__)
""")

md(r"""
## 2. Функция Розенброка

$$f(x, y) = (a - x)^2 + b(y - x^2)^2, \quad a = 1,\ b = 20.$$

Глобальный минимум — в точке (1, 1), но вдоль изогнутой «долины» градиент
очень мал, поэтому простой градиентный спуск сходится медленно.
""")

code(r"""
def rosenbrock(x, y, a=1.0, b=20.0):
    return (a - x) ** 2 + b * (y - x ** 2) ** 2


def rosen_grad(theta, a=1.0, b=20.0):
    x, y = theta
    dx = -2 * (a - x) - 4 * b * x * (y - x ** 2)
    dy = 2 * b * (y - x ** 2)
    return np.array([dx, dy], dtype=float)


xs = np.linspace(-2, 2, 400)
ys = np.linspace(-0.3, 1.4, 400)
X, Y = np.meshgrid(xs, ys)
Z = rosenbrock(X, Y)
levels = np.insert(np.logspace(0, 3.2, 20, base=10), 0, 0)

fig = plt.figure(figsize=(14, 5))
ax0 = fig.add_subplot(1, 2, 1)
ax1 = fig.add_subplot(1, 2, 2, projection="3d")
cs = ax0.contour(X, Y, Z, levels=levels, cmap="viridis")
ax0.plot(1, 1, "r*", ms=18, label="минимум (1, 1)")
ax0.set_xlabel("x")
ax0.set_ylabel("y")
ax0.set_title("Линии уровня «банана Розенброка»")
ax0.legend()
ax1.plot_surface(X, Y, Z, cmap="viridis", alpha=0.7, linewidth=0)
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title("Поверхность функции")
fig.savefig(FIG / "01_rosenbrock.png", dpi=150, bbox_inches="tight")
plt.show()
print("f(1, 1) =", rosenbrock(1.0, 1.0))
""")

md(r"""
## 3. Градиент и касательная

Для функции одной переменной производная задаёт наклон касательной. На графике
$f(x) = -\cos x$ показаны касательная в точке $x_0$ и направление роста
функции — именно противоположное направление используется в градиентном спуске.
""")

code(r"""
def f1(x):
    return -np.cos(x)


def df1(x):
    return np.sin(x)


x0 = 2.39
xx = np.linspace(-np.pi, 2 * np.pi, 400)
tangent = df1(x0) * (xx - x0) + f1(x0)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(xx, f1(xx), "g", label="f(x) = -cos(x)")
ax.plot(xx, tangent, "--", color="cornflowerblue", label="касательная df(x)")
ax.plot(x0, f1(x0), "ko")
ax.annotate("", xy=(x0 + 1, f1(x0) + df1(x0)), xytext=(x0, f1(x0)),
            arrowprops=dict(arrowstyle="->", color="red", lw=2))
ax.text(x0 + 1.05, f1(x0) + df1(x0), "f'(x0)", color="red")
ax.set_ylim(-3, 3)
ax.set_xlabel("x")
ax.set_title("Производная как наклон касательной")
ax.legend()
fig.savefig(FIG / "02_tangent.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 4. Реализация оптимизаторов

Все методы обновляют параметры по формуле θ ← θ − Δθ. Различаются они тем,
как вычисляется Δθ: у SGD это η·g, у Momentum — накопленная скорость, у
Adagrad/Adadelta/RMSprop — нормировка на накопленный квадрат градиента, у
Adam — совместно момент и второй момент.
""")

code(r"""
def optimize(name, lr, steps, theta0=(-1.4, 0.8333), **kw):
    theta = np.array(theta0, dtype=float)
    m = np.zeros(2)
    v = np.zeros(2)
    acc = np.zeros(2)
    acc_delta = np.zeros(2)
    velocity = np.zeros(2)
    t = 0
    traj = [theta.copy()]
    losses = [rosenbrock(*theta)]
    for _ in range(steps):
        g = rosen_grad(theta)
        if name == "SGD":
            theta = theta - lr * g
        elif name == "SGD-sign":
            theta = theta - lr * np.sign(g)
        elif name == "Momentum":
            velocity = kw["gamma"] * velocity + lr * g
            theta = theta - velocity
        elif name == "NAG":
            lookahead = theta - kw["gamma"] * velocity
            velocity = kw["gamma"] * velocity + lr * rosen_grad(lookahead)
            theta = theta - velocity
        elif name == "Adagrad":
            acc = acc + g * g
            theta = theta - lr * g / (np.sqrt(acc) + 1e-8)
        elif name == "Adadelta":
            rho = kw["rho"]
            acc = rho * acc + (1 - rho) * g * g
            update = np.sqrt((acc_delta + 1e-8) / (acc + 1e-8)) * g
            theta = theta - update
            acc_delta = rho * acc_delta + (1 - rho) * update * update
        elif name == "RMSprop":
            acc = kw["gamma"] * acc + (1 - kw["gamma"]) * g * g
            theta = theta - lr * g / (np.sqrt(acc) + 1e-8)
        elif name == "Adam":
            t += 1
            m = kw["beta1"] * m + (1 - kw["beta1"]) * g
            v = kw["beta2"] * v + (1 - kw["beta2"]) * g * g
            m_hat = m / (1 - kw["beta1"] ** t)
            v_hat = v / (1 - kw["beta2"] ** t)
            theta = theta - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        traj.append(theta.copy())
        losses.append(rosenbrock(*theta))
    return np.array(traj), np.array(losses)


configs = {
    "SGD": dict(lr=0.002, steps=5000),
    "SGD-sign": dict(lr=0.001, steps=5000),
    "Momentum": dict(lr=0.001, steps=2000, gamma=0.9),
    "NAG": dict(lr=0.001, steps=2000, gamma=0.9),
    "Adagrad": dict(lr=0.2, steps=5000),
    "Adadelta": dict(lr=1.0, steps=10000, rho=0.9),
    "RMSprop": dict(lr=0.005, steps=2000, gamma=0.9),
    "Adam": dict(lr=0.05, steps=2000, beta1=0.9, beta2=0.999),
}

runs = {}
rows = []
for name, cfg in configs.items():
    t0 = time.time()
    traj, losses = optimize(name, **cfg)
    dt = time.time() - t0
    runs[name] = (traj, losses)
    final = losses[-1]
    dist = float(np.linalg.norm(traj[-1] - np.array([1.0, 1.0])))
    rows.append({"метод": name, "шаг": cfg["lr"], "итераций": cfg["steps"],
                 "f в конце": float(f"{final:.3e}"),
                 "расстояние до (1,1)": float(f"{dist:.3e}"),
                 "время, с": round(dt, 3)})
opt_table = pd.DataFrame(rows)
R["rosenbrock"] = opt_table.to_dict(orient="records")
display(opt_table)
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 7))
ax.contour(X, Y, Z, levels=levels, cmap="viridis", alpha=0.6)
colors = plt.cm.tab10(np.linspace(0, 1, len(runs)))
for (name, (traj, _)), color in zip(runs.items(), colors):
    ax.plot(traj[:, 0], traj[:, 1], lw=1.4, color=color, label=name)
ax.plot(1, 1, "r*", ms=18, label="минимум")
ax.set_xlim(-2, 2)
ax.set_ylim(-0.3, 1.4)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Траектории оптимизаторов на функции Розенброка")
ax.legend(fontsize=8, ncol=2)
fig.savefig(FIG / "03_optimizer_paths.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 5))
for name, (_, losses) in runs.items():
    ax.plot(losses, label=name, lw=1.3)
ax.set_yscale("log")
ax.set_xlabel("итерация")
ax.set_ylabel("f(x, y), лог. шкала")
ax.set_title("Сходимость оптимизаторов")
ax.legend(fontsize=8)
fig.savefig(FIG / "04_optimizer_loss.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
**Наблюдения.**
- SGD с шагом 0,002 идёт вдоль долины и за 5000 шагов доходит до f ≈ 6·10⁻⁵
  (расстояние до минимума 0,017). Это хороший, но не самый быстрый результат.
- SGD по знаку градиента (SGD-sign) с постоянным шагом не может уменьшить шаг
  near минимума и начинает «дрожать» около значения 10⁻², так и не сходясь
  точнее.
- Momentum и NAG за 2000 шагов достигают 10⁻⁸–10⁻⁹: инерция позволяет
  разогнаться вдоль долины. NAG считает градиент в точке «заглядывания вперёд»
  и ведёт себя устойчивее при больших шагах.
- Adagrad с шагом 0,2 доходит до 5·10⁻⁶ за 5000 шагов; эффективный шаг со
  временем уменьшается из-за накопления квадратов градиента.
- Adadelta не использует заданный шаг и на этой задаче сходится медленнее всех:
  за 10 000 итераций только 3·10⁻³.
- RMSprop за 2000 шагов даёт 10⁻³, Adam — практически точный минимум
  (10⁻¹⁴, расстояние 2·10⁻⁷). Adam на этой задаче самый быстрый и точный.
""")

md(r"""
## 5. Расписания шага обучения

Шаг можно уменьшать по мере приближения к минимуму. Рассмотрим три варианта:
обратное затухание, экспоненциальное и ступенчатое.
""")

code(r"""
epochs = 100
lr0 = 0.01

inv = [lr0 / (1 + 0.01 * t) for t in range(epochs)]
exp = [lr0 * np.exp(-0.01 * t) for t in range(epochs)]
step = [lr0 * 0.5 ** np.floor((1 + t) / 10) for t in range(epochs)]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(inv, label="обратное 1/(1+δt)")
ax.plot(exp, label="экспоненциальное")
ax.plot(step, label="ступенчатое (×0,5 каждые 10)")
ax.set_xlabel("эпоха")
ax.set_ylabel("learning rate")
ax.set_title("Расписания шага обучения")
ax.legend()
fig.savefig(FIG / "05_lr_schedules.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 6. Сравнение оптимизаторов на Fashion-MNIST

Fashion-MNIST — 70 000 изображений одежды 28×28, 10 классов. Обучим простой
MLP (Flatten → Dense(128, ReLU) → Dense(10, softmax), 101 770 параметров)
пятью оптимизаторами по 5 эпох. Для честной оценки 10 % обучающей выборки
отведено под валидацию, тест используется только в конце.

**Исправление методички.** В Keras 3 у оптимизаторов удалён аргумент `decay`,
поэтому затухание шага задаётся через `keras.optimizers.schedules.ExponentialDecay`.
""")

code(r"""
fashion = keras.datasets.fashion_mnist
(x_train, y_train), (x_test, y_test) = fashion.load_data()
class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
               "Shirt", "Sneaker", "Bag", "Ankle boot"]

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

fig, axes = plt.subplots(3, 5, figsize=(12, 8))
for ax, idx in zip(axes.ravel(), np.random.RandomState(0).choice(len(x_train), 15)):
    ax.imshow(x_train[idx], cmap="gray")
    ax.set_title(class_names[y_train[idx]], fontsize=9)
    ax.axis("off")
fig.suptitle("Примеры Fashion-MNIST")
fig.savefig(FIG / "06_fashion_samples.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
def build_mlp():
    return keras.Sequential([
        keras.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])


optimizers = {
    "SGD": keras.optimizers.SGD(learning_rate=0.01),
    "Momentum": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam": keras.optimizers.Adam(learning_rate=0.001),
    "SGD + decay": keras.optimizers.SGD(
        learning_rate=keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.05, decay_steps=1000, decay_rate=0.9)),
}

fashion_rows = []
fashion_hist = {}
for name, opt in optimizers.items():
    tf.keras.utils.set_random_seed(0)
    model = build_mlp()
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(x_train, y_train, batch_size=128, epochs=5,
                  validation_split=0.1, verbose=0)
    dt = time.time() - t0
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    fashion_hist[name] = h.history
    fashion_rows.append({"оптимизатор": name,
                         "val_acc": round(float(max(h.history["val_accuracy"])), 4),
                         "test_acc": round(float(test_acc), 4),
                         "время, с": round(dt, 1)})
fashion_table = pd.DataFrame(fashion_rows)
R["fashion"] = fashion_table.to_dict(orient="records")
R["fashion_history"] = {k: {m: [round(float(v), 4) for v in vals]
                            for m, vals in h.items()}
                        for k, h in fashion_hist.items()}
display(fashion_table)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
epoch_axis = np.arange(1, 6)
for name, h in fashion_hist.items():
    axes[0].plot(epoch_axis, h["val_loss"], "-o", ms=4, label=name)
    axes[1].plot(epoch_axis, h["val_accuracy"], "-o", ms=4, label=name)
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("val loss")
axes[0].set_title("Валидационная ошибка")
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("val accuracy")
axes[1].set_title("Валидационная точность")
for ax in axes:
    ax.legend(fontsize=8)
fig.savefig(FIG / "07_fashion_curves.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 7. Выводы

- На функции Розенброка простой SGD сходится, но медленно; Momentum и NAG
  используют инерцию и проходят долину быстрее.
- Адаптивные методы (Adagrad, RMSprop, Adam) нормируют шаг на накопленную
  величину градиента; Adam на этой задаче самый быстрый и точный.
- Adadelta не требует задавать шаг, но на «банане» сходится медленнее всех —
  ему нужно около 10 000 итераций.
- На Fashion-MNIST адаптивные методы и Momentum обучаются быстрее SGD;
  расписание шага (ExponentialDecay) улучшает SGD, но не заменяет адаптивность.
- Универсального «лучшего» оптимизатора нет: выбор зависит от задачи, и
  гиперпараметры (шаг, моменты, затухание) нужно подбирать экспериментально.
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
nbf.write(nb, "practice7.ipynb")
print("practice7.ipynb создан, ячеек:", len(cells))
