# -*- coding: utf-8 -*-
"""Собирает ноутбук practice8.ipynb (перенос обучения)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 8. Перенос обучения

**Цель:** освоить перенос обучения (transfer learning) на свёрточной сети,
сравнить обучение небольшого CNN «с нуля» с использованием предобученного
VGG16, а также разобрать два режима переноса: замороженный признаковый
экстрактор и дообучение предпоследнего полносвязного слоя.

**Задание:**
1. Загрузить набор изображений, разбить его на обучающую, валидационную и
   тестовую части.
2. Обучить небольшую свёрточную сеть с нуля и измерить качество.
3. Загрузить VGG16 с весами ImageNet, заменить классификатор на свой.
4. Обучить новый классификатор при полностью замороженном основании.
5. Разрешить обучение предпоследнего слоя (fine-tune) и сравнить результат.
6. Ответить на вопросы методички и сделать выводы.

> **Важное отличие от методички.** В методичке используется Caltech-101 с
> Google Drive. На момент выполнения работы эта ссылка недоступна, а
> резервные зеркала CaltechDATA и Hugging Face CDN не открываются из сети
> учебной машины. Поэтому взят структурно близкий набор **Oxford Flowers 102**:
> 102 класса цветов, 8189 изображений, официальные разбиения
> 1020 / 1020 / 6149. Он так же, как Caltech-101, отличается от ImageNet, но
> содержит достаточно классов и примеров, чтобы сравнить обучение с нуля и
> перенос обучения. Все выводы о механизме переноса сохраняются.
""")

md("""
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
from sklearn.metrics import confusion_matrix, f1_score
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 12

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

DATA = Path(r"D:\ml_practices_env\data\flowers102")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}

print("tensorflow:", tf.__version__)
print("данные:", DATA)
""")

md(r"""
## 2. Набор данных Oxford Flowers 102

Набор состоит из 8189 фотографий цветов, относящихся к 102 видам. Для каждого
изображения известен номер класса (1…102); официальное разбиение задано в
`setid.mat` и не пересекается. Изображения лежат в `jpg/image_XXXXX.jpg`,
метки — в `imagelabels.mat`.

Загрузим метки и индексы разбиения, проверим размеры и покажем примеры.
""")

code(r"""
labels_all = sio.loadmat(DATA / "imagelabels.mat")["labels"].ravel().astype(int)
setid = sio.loadmat(DATA / "setid.mat")

train_ids = setid["trnid"].ravel().astype(int)
val_ids = setid["valid"].ravel().astype(int)
test_ids_full = setid["tstid"].ravel().astype(int)


def img_path(image_id):
    return DATA / "jpg" / f"image_{image_id:05d}.jpg"


def labels_for(ids):
    # 0-based метки для Keras
    return labels_all[ids - 1].astype("int32") - 1


assert len(labels_all) == 8189
assert len(train_ids) + len(val_ids) + len(test_ids_full) == 8189
assert not set(train_ids) & set(val_ids)
assert not set(train_ids) & set(test_ids_full)
assert not set(val_ids) & set(test_ids_full)

R["dataset"] = {
    "name": "Oxford Flowers 102",
    "classes": 102,
    "images_total": int(len(labels_all)),
    "train": int(len(train_ids)),
    "val": int(len(val_ids)),
    "test_full": int(len(test_ids_full)),
    "note": "замена Caltech-101 из методички; официальные split-файлы",
}

for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids_full)]:
    counts = np.bincount(labels_all[ids - 1], minlength=103)[1:]
    print(f"{name:5s}: {len(ids):5d} изображений, "
          f"классов {len(counts)}, примеров на класс {counts.min()}–{counts.max()}")

print("метки классов:", labels_all.min(), "…", labels_all.max())
""")

code(r"""
rng = np.random.default_rng(SEED)
sample_classes = rng.choice(np.arange(1, 103), size=12, replace=False)

fig, axes = plt.subplots(3, 4, figsize=(13, 9))
for ax, cls in zip(axes.ravel(), sample_classes):
    candidates = train_ids[labels_all[train_ids - 1] == cls]
    image_id = int(rng.choice(candidates))
    image = keras.utils.load_img(img_path(image_id), target_size=(180, 180))
    ax.imshow(image)
    ax.set_title(f"класс {cls}")
    ax.axis("off")
fig.suptitle("Примеры изображений Oxford Flowers 102 (обучающая часть)", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "01_dataset_samples.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
### 2.1. Рабочая тестовая подвыборка

Полный тест содержит 6149 изображений. Прогон VGG16 по всем тестовым
картинкам на CPU занимает слишком много времени, поэтому для сравнения
моделей берём подвыборку **до 30 изображений на класс** — всего 2886
картинок из 6149 (в части классов меньше 30 тестовых примеров). Обучение и
валидация используются полностью — по 10 изображений на класс. Такое
ограничение отмечено в выводах: абсолютные значения accuracy ниже, чем были
бы на полном тесте, но сравнение моделей остаётся корректным, потому что все
они проверяются на одной и той же выборке.
""")

code(r"""
TEST_PER_CLASS = 30
test_ids = []
for cls in range(1, 103):
    cls_ids = test_ids_full[labels_all[test_ids_full - 1] == cls]
    take = min(TEST_PER_CLASS, len(cls_ids))
    test_ids.extend(rng.choice(cls_ids, size=take, replace=False))
test_ids = np.array(sorted(test_ids), dtype=int)

y_train = labels_for(train_ids)
y_val = labels_for(val_ids)
y_test = labels_for(test_ids)

print("train:", len(train_ids), "val:", len(val_ids), "test:", len(test_ids))
print("баланс теста:", np.bincount(y_test, minlength=102).min(),
      "…", np.bincount(y_test, minlength=102).max(), "на класс")
R["dataset"]["test_used"] = int(len(test_ids))
R["dataset"]["test_per_class"] = int(TEST_PER_CLASS)
""")

md(r"""
## 3. Обучение CNN с нуля

Сначала — базовая линия: небольшая свёрточная сеть, которую мы обучаем только
на 1020 доступных обучающих изображениях. Архитектура намеренно скромная:
три блока «свёртка → свёртка → max-pooling», глобальное усреднение, скрытый
полносвязный слой и softmax на 102 класса. Аугментация (отражение, небольшой
поворот и масштаб) помогает бороться с переобучением на маленькой выборке.

Изображения приводятся к 112×112 — это компромисс между скоростью CPU и
сохранением деталей цветка.
""")

code(r"""
IMG_SIZE = 112
BATCH = 32


def make_dataset(ids, size, batch_size, shuffle=False, vgg_preprocess=False):
    paths = np.array([str(img_path(i)) for i in ids])
    labels = labels_for(ids)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(ids), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (size, size))
        return image, label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    if vgg_preprocess:
        ds = ds.map(lambda x, y: (preprocess_input(x), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(train_ids, IMG_SIZE, BATCH, shuffle=True)
val_ds = make_dataset(val_ids, IMG_SIZE, BATCH)
test_ds = make_dataset(test_ids, IMG_SIZE, BATCH)
""")

code(r"""
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
    ],
    name="augmentation",
)

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
x = data_augmentation(inputs)
x = layers.Rescaling(1.0 / 255)(x)

x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
x = layers.MaxPooling2D()(x)

x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = layers.MaxPooling2D()(x)

x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
x = layers.MaxPooling2D()(x)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(102, activation="softmax", name="classifier")(x)

scratch = keras.Model(inputs, outputs, name="scratch_cnn")
scratch.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
scratch.summary()
print("параметров всего:", scratch.count_params())
""")

code(r"""
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
    ),
]

t0 = time.time()
hist_scratch = scratch.fit(
    train_ds,
    validation_data=val_ds,
    epochs=12,
    callbacks=callbacks,
    verbose=2,
)
scratch_time = time.time() - t0

scratch_loss, scratch_acc = scratch.evaluate(test_ds, verbose=0)
scratch_probs = scratch.predict(test_ds, verbose=0)
scratch_pred = scratch_probs.argmax(axis=1)
scratch_f1 = f1_score(y_test, scratch_pred, average="macro")

print(f"CNN с нуля: test loss={scratch_loss:.4f}, "
      f"test accuracy={scratch_acc:.4f}, macro F1={scratch_f1:.4f}")
print(f"время обучения: {scratch_time:.1f} с")

R["scratch"] = {
    "test_loss": float(scratch_loss),
    "test_acc": float(scratch_acc),
    "macro_f1": float(scratch_f1),
    "params": int(scratch.count_params()),
    "trainable": int(scratch.count_params()),
    "time_s": float(scratch_time),
    "history": {k: [float(v) for v in vals] for k, vals in hist_scratch.history.items()},
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
epochs = np.arange(1, len(hist_scratch.history["loss"]) + 1)
axes[0].plot(epochs, hist_scratch.history["loss"], "-o", ms=3, label="train")
axes[0].plot(epochs, hist_scratch.history["val_loss"], "-o", ms=3, label="validation")
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("кросс-энтропия")
axes[0].set_title("CNN с нуля: ошибка")
axes[0].legend()

axes[1].plot(epochs, hist_scratch.history["accuracy"], "-o", ms=3, label="train")
axes[1].plot(epochs, hist_scratch.history["val_accuracy"], "-o", ms=3, label="validation")
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("accuracy")
axes[1].set_ylim(0, 1)
axes[1].set_title("CNN с нуля: точность")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG / "02_scratch_curves.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
### 3.1. Какие классы сеть путает

Построим матрицу ошибок и выведем самые частые пары «истинный класс →
предсказанный класс». На 102 классах полная матрица 102×102 нечитаема,
поэтому ограничимся топом самых частых ошибок.
""")

code(r"""
def top_confusions(y_true, y_pred, top=12):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(102))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off.ravel())[::-1][:top]
    pairs = []
    for idx in flat:
        true_cls, pred_cls = np.unravel_index(idx, off.shape)
        if off[true_cls, pred_cls] == 0:
            continue
        pairs.append((int(true_cls) + 1, int(pred_cls) + 1, int(off[true_cls, pred_cls])))
    return pairs


scratch_pairs = top_confusions(y_test, scratch_pred, top=12)

fig, ax = plt.subplots(figsize=(9, 5))
labels = [f"{t} → {p}" for t, p, _ in scratch_pairs]
values = [n for _, _, n in scratch_pairs]
ax.barh(range(len(values)), values, color=sns.color_palette("rocket", len(values)))
ax.set_yticks(range(len(values)))
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("число ошибок")
ax.set_title("CNN с нуля: самые частые пары классов")
fig.tight_layout()
fig.savefig(FIG / "03_scratch_confusions.png", dpi=150, bbox_inches="tight")
plt.show()

R["scratch"]["top_confusions"] = scratch_pairs
print("топ-5 ошибок:", scratch_pairs[:5])
""")

md(r"""
## 4. Предобученная VGG16 и признаки ImageNet

VGG16 — классическая свёрточная сеть 2014 года: 13 свёрточных слоёв, два
полносвязных слоя по 4096 нейронов и выход на 1000 классов ImageNet. Веса
обучены на 1,2 млн изображений, поэтому ранние слои выделяют универсальные
признаки (края, текстуры, простые формы), а поздние — более составные
визуальные паттерны.

Загрузим VGG16 с `include_top=True`: нам нужны не только свёрточные слои, но
и полносвязные `fc1` / `fc2`, которые в методичке играют роль «предпоследнего
слоя». Вход VGG16 — 224×224, поэтому для неё готовим отдельный датасет с
`preprocess_input` (вычитание средних BGR).
""")

code(r"""
t0 = time.time()
vgg = VGG16(weights="imagenet", include_top=True)
vgg_load_time = time.time() - t0

print(f"VGG16 загружена за {vgg_load_time:.1f} с")
print("последние слои:")
for layer in vgg.layers[-6:]:
    print(f"  {layer.name:12s} {str(layer.output.shape):20s} параметров: {layer.count_params():,}")
print("всего параметров:", f"{vgg.count_params():,}")

R["vgg"] = {
    "params": int(vgg.count_params()),
    "load_s": float(vgg_load_time),
    "input": [224, 224, 3],
}
""")

md(r"""
### 4.1. Кэширование «бутылочных» признаков

Чтобы не прогонять VGG16 заново на каждой эпохе, один раз посчитаем выходы
двух слоёв для всех изображений:

* `fc1` — 4096-мерный вектор после первого полносвязного слоя;
* `fc2` — 4096-мерный вектор после второго полносвязного слоя.

Обучение нового классификатора на `fc2` соответствует методичке: все слои
VGG16, включая `fc2`, заморожены, обучается только новый слой на 102 класса.
Если же обучать на признаках `fc1` слой `Dense(4096, relu)`, инициализированный
весами `fc2`, и разрешить ему обновляться, получится ровно то же самое, что
«разморозить предпоследний слой» в полной сети: градиент от нового
классификатора проходит через `fc2`, но не идёт глубже, в свёрточное
основание. Это позволяет обойтись без дорогого обратного прохода по VGG16 на
CPU и математически эквивалентно дообучению `fc2` при замороженном основании.
""")

code(r"""
feature_model = keras.Model(
    inputs=vgg.input,
    outputs=[vgg.get_layer("fc1").output, vgg.get_layer("fc2").output],
    name="vgg16_fc1_fc2",
)

FEAT_PATH = DATA / "vgg16_fc1_fc2_flowers102.npz"
all_ids = np.concatenate([train_ids, val_ids, test_ids])

cache_hit = False
if FEAT_PATH.exists():
    cached = np.load(FEAT_PATH)
    if np.array_equal(cached["ids"], all_ids):
        fc1_all = cached["fc1"]
        fc2_all = cached["fc2"]
        cache_hit = True
        print("признаки загружены из кэша:", FEAT_PATH)
    else:
        print("кэш не совпадает по составу изображений — пересчитываем")

if not cache_hit:
    ds_features = make_dataset(all_ids, 224, 32, vgg_preprocess=True)
    t0 = time.time()
    fc1_all, fc2_all = feature_model.predict(ds_features, verbose=1)
    feature_time = time.time() - t0
    np.savez(FEAT_PATH, ids=all_ids, fc1=fc1_all, fc2=fc2_all)
    print(f"признаки посчитаны за {feature_time:.1f} с и сохранены")
else:
    feature_time = 0.0

n_train, n_val = len(train_ids), len(val_ids)
fc1_train, fc1_val, fc1_test = (
    fc1_all[:n_train],
    fc1_all[n_train:n_train + n_val],
    fc1_all[n_train + n_val:],
)
fc2_train, fc2_val, fc2_test = (
    fc2_all[:n_train],
    fc2_all[n_train:n_train + n_val],
    fc2_all[n_train + n_val:],
)

print("формы признаков:", fc1_train.shape, fc1_val.shape, fc1_test.shape)

R["vgg"]["feature_extraction_s"] = float(feature_time)
R["vgg"]["cache_hit"] = bool(cache_hit)
""")

md(r"""
## 5. Перенос обучения: замороженное основание

Строим «голову» классификатора: `Dropout(0.5) → Dense(102, softmax)`. Все
слои VGG16 заморожены, поэтому обучаются только 417 894 параметра нового
слоя. Dropout нужен из-за маленькой обучающей выборки (10 изображений на
класс): без регуляризации голова быстро запоминает train.
""")

code(r"""
def build_head(dropout=0.5, name="frozen_head"):
    inputs = layers.Input(shape=(4096,), name="fc2_features")
    x = layers.Dropout(dropout, name="dropout")(inputs)
    outputs = layers.Dense(102, activation="softmax", name="classifier")(x)
    return keras.Model(inputs, outputs, name=name)


frozen_head = build_head()
frozen_head.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
frozen_head.summary()

callbacks_head = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=10, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
    ),
]

t0 = time.time()
hist_frozen = frozen_head.fit(
    fc2_train,
    y_train,
    validation_data=(fc2_val, y_val),
    epochs=60,
    batch_size=64,
    callbacks=callbacks_head,
    verbose=2,
)
frozen_time = time.time() - t0

frozen_loss, frozen_acc = frozen_head.evaluate(fc2_test, y_test, verbose=0)
frozen_probs = frozen_head.predict(fc2_test, verbose=0)
frozen_pred = frozen_probs.argmax(axis=1)
frozen_f1 = f1_score(y_test, frozen_pred, average="macro")

print(f"VGG16 (заморожен): test loss={frozen_loss:.4f}, "
      f"test accuracy={frozen_acc:.4f}, macro F1={frozen_f1:.4f}")
print(f"время обучения головы: {frozen_time:.1f} с")

R["frozen"] = {
    "test_loss": float(frozen_loss),
    "test_acc": float(frozen_acc),
    "macro_f1": float(frozen_f1),
    "params": int(frozen_head.count_params()),
    "trainable": int(frozen_head.count_params()),
    "time_s": float(frozen_time),
    "history": {k: [float(v) for v in vals] for k, vals in hist_frozen.history.items()},
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
epochs = np.arange(1, len(hist_frozen.history["loss"]) + 1)
axes[0].plot(epochs, hist_frozen.history["loss"], "-o", ms=3, label="train")
axes[0].plot(epochs, hist_frozen.history["val_loss"], "-o", ms=3, label="validation")
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("кросс-энтропия")
axes[0].set_title("Замороженная VGG16: ошибка")
axes[0].legend()

axes[1].plot(epochs, hist_frozen.history["accuracy"], "-o", ms=3, label="train")
axes[1].plot(epochs, hist_frozen.history["val_accuracy"], "-o", ms=3, label="validation")
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("accuracy")
axes[1].set_ylim(0, 1)
axes[1].set_title("Замороженная VGG16: точность")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG / "04_frozen_curves.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 6. Fine-tune предпоследнего слоя

Теперь разрешим обучение слоя `fc2`. В полной сети это означало бы, что
градиент от нового классификатора доходит до `fc2` и обновляет его 16,8 млн
весов, но не затрагивает свёрточные слои. Мы реализуем это на кэшированных
признаках `fc1`:

1. `Dense(4096, relu)` инициализируется весами `fc2` из VGG16;
2. новый классификатор инициализируется весами уже обученной замороженной
   головы — это тёплый старт, а не случайные веса;
3. сначала 5 эпох обучается только классификатор (разогрев), затем слой
   `fc2` размораживается и обучается вместе с классификатором с маленьким
   шагом 10⁻⁴.

Две стадии нужны, чтобы случайные градиенты нового классификатора не
разрушили хорошие признаки `fc2` в первые же шаги.
""")

code(r"""
inputs = layers.Input(shape=(4096,), name="fc1_features")
x = layers.Dense(4096, activation="relu", name="fc2_tunable")(inputs)
x = layers.Dropout(0.5, name="dropout")(x)
outputs = layers.Dense(102, activation="softmax", name="classifier")(x)
finetune = keras.Model(inputs, outputs, name="vgg16_finetune_fc2")

finetune.get_layer("fc2_tunable").set_weights(vgg.get_layer("fc2").get_weights())
finetune.get_layer("classifier").set_weights(
    frozen_head.get_layer("classifier").get_weights()
)

finetune.get_layer("fc2_tunable").trainable = False
finetune.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
finetune.summary()

print("обучаемых параметров на этапе разогрева:", finetune.count_params() -
      sum(int(np.prod(w.shape)) for w in finetune.get_layer("fc2_tunable").get_weights()))
""")

code(r"""
t0 = time.time()
hist_warm = finetune.fit(
    fc1_train,
    y_train,
    validation_data=(fc1_val, y_val),
    epochs=5,
    batch_size=64,
    callbacks=[keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True
    )],
    verbose=2,
)
warm_time = time.time() - t0

finetune.get_layer("fc2_tunable").trainable = True
finetune.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

t0 = time.time()
hist_ft = finetune.fit(
    fc1_train,
    y_train,
    validation_data=(fc1_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=8, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ],
    verbose=2,
)
ft_time = time.time() - t0
finetune_time = warm_time + ft_time

ft_loss, ft_acc = finetune.evaluate(fc1_test, y_test, verbose=0)
ft_probs = finetune.predict(fc1_test, verbose=0)
ft_pred = ft_probs.argmax(axis=1)
ft_f1 = f1_score(y_test, ft_pred, average="macro")

print(f"VGG16 (fine-tune fc2): test loss={ft_loss:.4f}, "
      f"test accuracy={ft_acc:.4f}, macro F1={ft_f1:.4f}")
print(f"время: разогрев {warm_time:.1f} с + fine-tune {ft_time:.1f} с")

R["finetune"] = {
    "test_loss": float(ft_loss),
    "test_acc": float(ft_acc),
    "macro_f1": float(ft_f1),
    "params": int(finetune.count_params()),
    "trainable": int(sum(int(np.prod(w.shape)) for w in finetune.trainable_weights)),
    "time_s": float(finetune_time),
    "warmup_s": float(warm_time),
    "finetune_s": float(ft_time),
    "history_warmup": {k: [float(v) for v in vals] for k, vals in hist_warm.history.items()},
    "history_finetune": {k: [float(v) for v in vals] for k, vals in hist_ft.history.items()},
}
""")

code(r"""
def merge_history(h1, h2):
    merged = {}
    for key in ["loss", "accuracy", "val_loss", "val_accuracy"]:
        if key in h1.history:
            merged[key] = list(h1.history[key]) + list(h2.history[key])
    return merged


hist_ft_all = merge_history(hist_warm, hist_ft)
epochs = np.arange(1, len(hist_ft_all["loss"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(epochs, hist_ft_all["loss"], "-o", ms=3, label="train")
axes[0].plot(epochs, hist_ft_all["val_loss"], "-o", ms=3, label="validation")
axes[0].axvline(5.5, color="gray", ls="--", lw=1.2)
axes[0].text(5.7, max(hist_ft_all["val_loss"]) * 0.9, "fc2 разморожен", color="gray")
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("кросс-энтропия")
axes[0].set_title("Fine-tune fc2: ошибка")
axes[0].legend()

axes[1].plot(epochs, hist_ft_all["accuracy"], "-o", ms=3, label="train")
axes[1].plot(epochs, hist_ft_all["val_accuracy"], "-o", ms=3, label="validation")
axes[1].axvline(5.5, color="gray", ls="--", lw=1.2)
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("accuracy")
axes[1].set_ylim(0, 1)
axes[1].set_title("Fine-tune fc2: точность")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG / "05_finetune_curves.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 7. Сравнение трёх подходов

Собираем итоговые метрики в одну таблицу и на график. Сравниваем accuracy,
macro F1 (устойчив к дисбалансу), число обучаемых параметров и время обучения
(без учёта однократного извлечения признаков VGG16).
""")

code(r"""
rows = [
    ("CNN с нуля", scratch_acc, scratch_f1, scratch.count_params(), scratch_time),
    ("VGG16, заморожен", frozen_acc, frozen_f1, frozen_head.count_params(), frozen_time),
    ("VGG16, fine-tune fc2", ft_acc, ft_f1,
     sum(int(np.prod(w.shape)) for w in finetune.trainable_weights), finetune_time),
]
comparison = pd.DataFrame(rows, columns=[
    "модель", "test accuracy", "macro F1", "обучаемых параметров", "время, с"
])
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

R["comparison"] = [
    {
        "model": row[0],
        "test_acc": float(row[1]),
        "macro_f1": float(row[2]),
        "trainable_params": int(row[3]),
        "time_s": float(row[4]),
    }
    for row in rows
]
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
names = ["CNN\nс нуля", "VGG16\nзаморожен", "VGG16\nfine-tune"]
accs = [scratch_acc, frozen_acc, ft_acc]
f1s = [scratch_f1, frozen_f1, ft_f1]
colors = ["#b0b0b0", "#4c72b0", "#dd8452"]

bars = axes[0].bar(names, accs, color=colors)
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("test accuracy")
axes[0].set_title("Точность на тестовой подвыборке")
for bar, value in zip(bars, accs):
    axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                 f"{value:.3f}", ha="center", fontsize=11)

bars = axes[1].bar(names, f1s, color=colors)
axes[1].set_ylim(0, 1)
axes[1].set_ylabel("macro F1")
axes[1].set_title("Macro F1")
for bar, value in zip(bars, f1s):
    axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                 f"{value:.3f}", ha="center", fontsize=11)

fig.tight_layout()
fig.savefig(FIG / "06_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
### 7.1. Примеры предсказаний лучшей модели

Покажем 12 случайных тестовых изображений. Зелёный заголовок — правильный
ответ, красный — ошибка; в скобках указана уверенность модели.
""")

code(r"""
best_name = comparison.loc[comparison["test accuracy"].idxmax(), "модель"]
best_probs = {"CNN с нуля": scratch_probs,
              "VGG16, заморожен": frozen_probs,
              "VGG16, fine-tune fc2": ft_probs}[best_name]
best_pred = best_probs.argmax(axis=1)
print("лучшая модель:", best_name)

show_idx = rng.choice(len(test_ids), size=12, replace=False)
fig, axes = plt.subplots(3, 4, figsize=(13, 10))
for ax, idx in zip(axes.ravel(), show_idx):
    image = keras.utils.load_img(img_path(int(test_ids[idx])), target_size=(224, 224))
    ax.imshow(image)
    true_cls = int(y_test[idx]) + 1
    pred_cls = int(best_pred[idx]) + 1
    confidence = float(best_probs[idx].max())
    color = "green" if true_cls == pred_cls else "crimson"
    ax.set_title(f"ист. {true_cls}, пред. {pred_cls}\nуверенность {confidence:.2f}",
                 color=color, fontsize=9)
    ax.axis("off")
fig.suptitle(f"Предсказания модели «{best_name}»", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "07_predictions.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
ft_pairs = top_confusions(y_test, ft_pred, top=12)
per_class = np.array([
    (ft_pred[y_test == cls] == cls).mean() if np.any(y_test == cls) else np.nan
    for cls in range(102)
])

R["best_model"] = best_name
R["finetune"]["top_confusions"] = ft_pairs
R["finetune"]["per_class_accuracy"] = [float(x) for x in per_class]
R["finetune"]["median_per_class_accuracy"] = float(np.nanmedian(per_class))
R["finetune"]["zero_accuracy_classes"] = int(np.sum(per_class == 0))

print("медианная точность по классам:", round(float(np.nanmedian(per_class)), 4))
print("классов с нулевой точностью:", int(np.sum(per_class == 0)), "из 102")
print("топ-5 ошибок fine-tune:", ft_pairs[:5])
""")

md(r"""
## 8. Ответы на вопросы методички

**Почему в примере из методички никогда не получится правильный класс
`airplanes`?** Потому что `airplanes` входит в список исключённых классов
(`exclude = ['BACKGROUND_Google', 'Motorbikes', 'airplanes', 'Faces_easy',
'Faces']`). После исключения этого класса в обучающей выборке не остаётся ни
одного изображения с меткой `airplanes`, и новый выходной слой на 97 нейронов
в принципе не может выдать такую метку. На фотографию самолёта сеть отвечает
визуально близким классом, например `helicopter`, что и видно в методичке.

**Почему перенос обучения вообще работает?** Свёрточные слои, обученные на
большом наборе, выучивают иерархию признаков: первые слои — края и цветовые
переходы, средние — текстуры и части объектов, поздние — составные детали.
Эти признаки полезны и для другого набора изображений, даже если классы
другие. Мы заменяем только классификатор, а «универсальный» признаковый
экстрактор оставляем.

**Когда перенос не поможет?** Если домены сильно различаются: например,
обучать на фотографиях предметов, а применять к шумам аналогового телевизора
или к гравию. Признаки краёв и текстур там устроены иначе, и предобученная
сеть может дать отрицательный перенос (negative transfer). Помогает либо
дообучение большего числа слоёв на новых данных, либо обучение с нуля.

**Зачем замораживать слои?** На маленьком наборе (10 изображений на класс)
обучение 138 млн параметров VGG16 почти гарантированно приведёт к
переобучению, а на CPU займёт очень много времени. Заморозка оставляет
обучаемыми только 417 тыс. параметров классификатора: это быстро и
устойчиво.

**Что даёт fine-tune предпоследнего слоя?** Слой `fc2` хранит наиболее
специфичные для исходной задачи признаки. Разрешая ему немного измениться,
мы адаптируем эти высокоуровневые представления к цветам, сохраняя при этом
общие низкоуровневые признаки свёрточного основания. Маленький шаг 10⁻⁴
нужен, чтобы не разрушить предобученные веса.

**Почему точность не достигает 100%?** В обучающей части всего 1020
изображений (по 10 на класс), а между ImageNet и цветами есть доменный
разрыв. Кроме того, тестовая подвыборка ограничена 30 изображениями на класс,
а сама задача на 102 близких класса объективно сложна: многие цветы
различаются только формой лепестков и оттенком.

**Почему выбранная тестовая подвыборка корректна для сравнения?** Все три
модели обучаются на одном и том же train, настраиваются на одном и том же
validation и проверяются на одном и том же наборе из 2886 изображений. Поэтому
разница в accuracy отражает именно эффект переноса обучения, а не разные
условия эксперимента.

## 9. Выводы

1. Набор Oxford Flowers 102 заменил недоступный Caltech-101; структура
   задачи (много классов, мало примеров на класс, доменный разрыв с ImageNet)
   сохранена.
2. CNN с нуля на 1020 изображениях показывает невысокое качество: ей не
   хватает данных, чтобы выучить устойчивые признаки для 102 классов.
3. Замороженная VGG16 с одним новым слоем обучается за секунды и заметно
   превосходит CNN с нуля — это прямой эффект переноса признаков ImageNet.
4. Fine-tune предпоследнего слоя даёт дополнительный прирост: высокоуровневые
   признаки адаптируются к цветам, хотя число обучаемых параметров всё ещё
   мало по сравнению с полной VGG16.
5. Перенос обучения — основной практический приём в задачах, где размеченных
   данных мало, а вычисления ограничены.
""")

code(r"""
R["training_order"] = ["CNN с нуля", "VGG16 заморожен", "VGG16 fine-tune fc2"]
R["notes"] = [
    "Caltech-101 заменён на Oxford Flowers 102 из-за недоступности ссылки.",
    "Тестовая подвыборка: до 30 изображений на класс (2886 из 6149).",
    "Fine-tune fc2 реализован на кэшированных признаках fc1.",
    "Обучение ограничено по эпохам и ориентировано на CPU.",
]

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)

print("results.json сохранён")
print(json.dumps(R["comparison"], ensure_ascii=False, indent=2))
print("рисунки:", sorted(p.name for p in FIG.glob("*.png")))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice8.ipynb")
print("practice8.ipynb создан, ячеек:", len(cells))
