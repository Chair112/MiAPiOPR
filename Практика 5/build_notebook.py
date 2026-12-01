# -*- coding: utf-8 -*-
"""Собирает ноутбук practice5.ipynb (виды свёрток)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip(chr(10))))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip(chr(10))))


md(r"""
# Практика 5. Виды свёрток

**Цель:** разобраться, как работает двумерная свёртка, научиться рассчитывать
размер выхода для разных параметров, познакомиться с обычной, групповой,
распределённой (dilated), транспонированной и разделимой свёртками в Keras.

**Задание:**
1. Реализовать свёртку вручную для изображения 5×5 и ядра 3×3, проверить
   результат из методички.
2. Вывести и проверить формулу размера выхода для разных kernel_size, strides,
   padding и dilation_rate.
3. Исследовать параметры Conv2D: filters, kernel_size, strides, padding, groups.
4. Сравнить число весов обычной и разделимой свёрток при одинаковом выходе.
5. Показать работу Conv2DTranspose и распределённой свёртки.
6. Применить ручные ядра (края, размытие, повышение резкости) к изображению.
""")

md(r"""
## 1. Импорт библиотек
""")

code(r"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.ndimage import zoom
from scipy.signal import convolve2d
from sklearn.datasets import load_digits

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}

print("tensorflow:", tf.__version__)
print("Keras:", tf.keras.__version__)
""")

md(r"""
## 2. Свёртка вручную

Возьмём бинарное изображение 5×5 и ядро 3×3 из методички. При `padding="valid"`
окно 3×3 скользит по изображению, и на каждом шаге считается скалярное
произведение фрагмента и ядра. Получается карта признаков 3×3. В тексте
методички указано «4×4», но это опечатка: формула (5 − 3)/1 + 1 даёт 3, и на
самом рисунке методички сетка результата тоже 3×3.
""")

code(r"""
image = np.array([
    [1, 1, 1, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 0],
    [0, 1, 1, 0, 0],
], dtype=float)

kernel = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1],
], dtype=float)


def conv2d_valid(img, ker):
    kh, kw = ker.shape
    out = np.zeros((img.shape[0] - kh + 1, img.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(img[i:i + kh, j:j + kw] * ker)
    return out


feature = conv2d_valid(image, kernel)
print("Карта признаков:\n", feature)
print("Размер выхода:", feature.shape)
R["manual_conv"] = {"image_shape": list(image.shape),
                    "kernel_shape": list(kernel.shape),
                    "feature": feature.astype(int).tolist()}
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
axes[0].imshow(image, cmap="Greys", vmin=0, vmax=1)
for (i, j), v in np.ndenumerate(image):
    axes[0].text(j, i, int(v), ha="center", va="center", color="red", fontsize=11)
axes[0].set_title("Вход 5×5")
axes[1].imshow(kernel, cmap="Greys", vmin=0, vmax=1)
for (i, j), v in np.ndenumerate(kernel):
    axes[1].text(j, i, int(v), ha="center", va="center", color="red", fontsize=11)
axes[1].set_title("Ядро 3×3")
im = axes[2].imshow(feature, cmap="Greens")
for (i, j), v in np.ndenumerate(feature):
    axes[2].text(j, i, int(v), ha="center", va="center", color="black", fontsize=11)
axes[2].set_title("Карта признаков 3×3")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes[2], fraction=0.046)
fig.savefig(FIG / "01_manual_conv.png", dpi=150, bbox_inches="tight")
plt.show()

print("Проверка формулы: (5 - 3)/1 + 1 =", (5 - 3) // 1 + 1)
""")

md(r"""
## 3. Формула размера выхода

Для `padding="valid"`:

$$n_{out} = \left\lfloor \frac{n_{in} - k}{s} \right\rfloor + 1,$$

для `padding="same"` при `s = 1` размер сохраняется. При распределённой свёртке
эффективный размер ядра равен

$$k_{eff} = k + (k - 1)(d - 1),$$

где `d` — `dilation_rate`. Проверим эти формулы для набора конфигураций.
""")

code(r"""
def out_size(n, k, s=1, p=0, d=1):
    k_eff = k + (k - 1) * (d - 1)
    return (n + 2 * p - k_eff) // s + 1


rows = []
for n, k, s, p, d in [(28, 2, 2, 0, 1), (28, 3, 1, 0, 1), (28, 2, 1, 1, 1),
                      (28, 3, 1, 0, 4), (28, 5, 2, 2, 1), (5, 3, 1, 0, 1)]:
    rows.append({"n": n, "k": k, "s": s, "pad": p, "dilation": d,
                 "k_eff": k + (k - 1) * (d - 1), "out": out_size(n, k, s, p, d)})
formula = pd.DataFrame(rows)
R["formula_table"] = formula.to_dict(orient="records")
display(formula)
""")

md(r"""
## 4. Conv2D в Keras: filters, kernel_size, strides, padding

Создадим вход (4, 28, 28, 12) — 4 примера, 28×28, 12 каналов — и посмотрим,
как меняются форма выхода и число параметров. Число параметров обычной свёртки:

$$k_h \cdot k_w \cdot C_{in} \cdot F + F.$$
""")

code(r"""
x = tf.random.normal((4, 28, 28, 12))

configs = [
    ("10 фильтров, 3×3", dict(filters=10, kernel_size=3)),
    ("1 фильтр, 2×3", dict(filters=1, kernel_size=(2, 3))),
    ("1 фильтр, 2×2, stride (2,3)", dict(filters=1, kernel_size=2, strides=(2, 3))),
    ("1 фильтр, 2×2, same", dict(filters=1, kernel_size=2, padding="same")),
    ("6 фильтров, 3×3, stride 2", dict(filters=6, kernel_size=3, strides=2)),
    ("6 фильтров, 3×3, dilation 2", dict(filters=6, kernel_size=3, dilation_rate=2)),
]

rows = []
for name, cfg in configs:
    layer = tf.keras.layers.Conv2D(**cfg)
    y = layer(x)
    params = int(np.sum([np.prod(v.shape) for v in layer.trainable_variables]))
    rows.append({"конфигурация": name, "output": str(tuple(y.shape)),
                 "параметров": params})
conv_table = pd.DataFrame(rows)
R["conv2d"] = rows
display(conv_table)
""")

md(r"""
Формы совпадают с формулой: например, для ядра 2×2 и stride (2, 3) получаем
`(28-2)//2+1 = 14` по ширине и `(28-2)//3+1 = 9` по высоте, то есть
(4, 14, 9, 1). Для `same` размер сохраняется, а для dilation 2 эффективное
ядро 3 + 2 = 5, поэтому выход 24×24.

### 4.1. Групповая свёртка

`groups` делит входные каналы на группы; каждая группа обрабатывается своей
частью фильтров. Выход сохраняет размер, но число весов уменьшается в число
групп раз.
""")

code(r"""
rows = []
for groups in (1, 3, 6):
    layer = tf.keras.layers.Conv2D(6, 2, groups=groups)
    y = layer(x)
    shapes = [tuple(v.shape) for v in layer.trainable_variables]
    params = int(np.sum([np.prod(v.shape) for v in layer.trainable_variables]))
    rows.append({"groups": groups, "kernel": str(shapes[0]), "bias": str(shapes[1]),
                 "output": str(tuple(y.shape)), "параметров": params})
groups_table = pd.DataFrame(rows)
R["groups"] = rows
display(groups_table)
print("В методичке сказано, что groups не работает на CPU; в TensorFlow "
      f"{tf.__version__} групповая свёртка на CPU выполняется корректно.")
""")

md(r"""
## 5. Распределённая (dilated) свёртка

`dilation_rate` расширяет ядро, не увеличивая число весов: между элементами
ядра вставляются пропуски. Это увеличивает рецептивное поле и помогает
работать с объектами разного масштаба.
""")

code(r"""
rows = []
for d in (1, 2, 4):
    layer = tf.keras.layers.Conv2D(1, 3, dilation_rate=d)
    y = layer(x)
    params = int(np.sum([np.prod(v.shape) for v in layer.trainable_variables]))
    rows.append({"dilation_rate": d, "эффективное ядро": 3 + 2 * (d - 1),
                 "output": str(tuple(y.shape)), "параметров": params})
dilation_table = pd.DataFrame(rows)
R["dilation"] = rows
display(dilation_table)
""")

md(r"""
## 6. Транспонированная свёртка

`Conv2DTranspose` увеличивает пространственный размер. Формула для
`padding="valid"`:

$$n_{out} = (n_{in} - 1) \cdot s + k_{eff}.$$

Проверим её для stride 2 и dilation 2.
""")

code(r"""
rows = []
for name, cfg in [
    ("Conv2D, k=3, s=2", dict(filters=1, kernel_size=3, strides=2)),
    ("Conv2DTranspose, k=3, s=2", dict(filters=1, kernel_size=3, strides=2)),
    ("Conv2DTranspose, k=3, d=2", dict(filters=1, kernel_size=3, dilation_rate=2)),
]:
    cls = tf.keras.layers.Conv2DTranspose if "Transpose" in name else tf.keras.layers.Conv2D
    layer = cls(**cfg)
    y = layer(x)
    rows.append({"слой": name, "output": str(tuple(y.shape))})
transpose_table = pd.DataFrame(rows)
R["transpose"] = rows
display(transpose_table)

layer = tf.keras.layers.Conv2DTranspose(1, 3, strides=2)
y = layer(x)
print("Проверка: (28-1)*2 + 3 =", (28 - 1) * 2 + 3)
""")

code(r"""
# Наглядно: «размножение» одного числа
inp = np.zeros((1, 3, 3, 1), dtype="float32")
inp[0, 1, 1, 0] = 1.0
up = tf.keras.layers.Conv2DTranspose(1, 3, strides=2, padding="valid")
out = up(inp).numpy()[0, :, :, 0]

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].imshow(inp[0, :, :, 0], cmap="Blues")
axes[0].set_title("Вход 3×3: одна единица")
axes[1].imshow(out, cmap="Blues")
axes[1].set_title(f"Выход {out.shape[0]}×{out.shape[1]}")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig(FIG / "02_transpose.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 7. Разделимая свёртка

`SeparableConv2D` выполняет две операции: depthwise-свёртку (каждый входной
канал отдельно) и pointwise-свёртку 1×1 (смешивание каналов). Число весов:

$$k_h k_w C_{in} + C_{in} F + F$$

вместо $k_h k_w C_{in} F + F$ у обычной свёртки. Сравним при одинаковом выходе.
""")

code(r"""
rows = []
for filters in (6, 16):
    conv = tf.keras.layers.Conv2D(filters, 2)
    sep = tf.keras.layers.SeparableConv2D(filters, 2)
    y1, y2 = conv(x), sep(x)
    p1 = int(np.sum([np.prod(v.shape) for v in conv.trainable_variables]))
    p2 = int(np.sum([np.prod(v.shape) for v in sep.trainable_variables]))
    rows.append({"filters": filters, "Conv2D params": p1,
                 "Separable params": p2,
                 "выигрыш": round(p1 / p2, 2),
                 "output": str(tuple(y2.shape))})
sep_table = pd.DataFrame(rows)
R["separable"] = rows
display(sep_table)

sep = tf.keras.layers.SeparableConv2D(6, 2)
y = sep(x)
print("Формы весов SeparableConv2D:", [tuple(v.shape) for v in sep.trainable_variables])
print("Обычная: 2*2*12*6 + 6 =", 2 * 2 * 12 * 6 + 6)
print("Разделимая: 2*2*12 + 12*6 + 6 =", 2 * 2 * 12 + 12 * 6 + 6)
""")

md(r"""
## 8. Ручные ядра на реальном изображении

Применим к цифре из `digits` (увеличенной до 64×64) четыре ядра: тождественное,
детектор краёв, размытие и повышение резкости. Свёртка считается через
`scipy.signal.convolve2d` с режимом `same`.
""")

code(r"""
digits = load_digits()
img = digits.images[0]
img_big = zoom(img, 8, order=1)
img_big = (img_big - img_big.min()) / (img_big.max() - img_big.min())

kernels = {
    "тождественное": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]),
    "края (Sobel X)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
    "размытие": np.ones((3, 3)) / 9,
    "резкость": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
}

fig, axes = plt.subplots(1, 5, figsize=(17, 4))
axes[0].imshow(img_big, cmap="gray")
axes[0].set_title("исходная цифра")
for ax, (name, ker) in zip(axes[1:], kernels.items()):
    res = convolve2d(img_big, ker, mode="same", boundary="symm")
    ax.imshow(res, cmap="gray")
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig(FIG / "03_kernels_digits.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
Разные ядра выделяют разные признаки: детектор краёв подчёркивает контуры,
размытие подавляет шум, резкость усиливает перепады. В CNN ядра не задаются
вручную, а обучаются, но принцип остаётся тем же.
""")

md(r"""
## 9. Ответы и выводы

- Размер выхода обычной свёртки: `(n + 2p - k)//s + 1`; для dilation
  используется эффективное ядро `k + (k-1)(d-1)`.
- `padding="same"` сохраняет пространственный размер при stride 1.
- `groups` уменьшает число весов в число групп раз, не меняя форму выхода.
- `Conv2DTranspose` увеличивает размер: `(n-1)*s + k_eff`.
- `SeparableConv2D` при 6 фильтрах и 12 входных каналах имеет 126 весов против
  294 у обычной свёртки — примерно в 2,3 раза меньше при том же выходе.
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
nbf.write(nb, "practice5.ipynb")
print("practice5.ipynb создан, ячеек:", len(cells))
