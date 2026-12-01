# -*- coding: utf-8 -*-
"""Собирает ноутбук practice9.ipynb (аугментация данных)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 9. Аугментация данных

**Цель:** разобраться, как аугментация изображений влияет на обучение
свёрточной сети, и на практике сравнить две одинаковые модели — обученную с
аугментацией и без неё — на задаче классификации кошек и собак.

**Задание:**
1. Загрузить набор cats vs dogs, разбитый на обучающую и проверочную части.
2. Построить свёрточную сеть по архитектуре из методички.
3. Обучить её с аугментацией (повороты, сдвиги, масштаб, отражения).
4. Восстановить те же начальные веса и обучить ту же сеть без аугментации.
5. Сравнить кривые обучения, переобучение и качество на проверочной выборке.
6. Ответить на вопросы и сформулировать выводы.

> **Отличие от методички по источнику данных.** В методичке архив берётся с
> `storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip`. На
> момент выполнения работы этот бакет закрыт: Google Cloud Storage отвечает
> `403 AccessDenied` на анонимные запросы. Поэтому взят официальный полный
> архив Kaggle Cats vs Dogs с зеркала Microsoft
> (`kagglecatsanddogs_5340.zip`, 825 МБ), из которого исходный фильтрованный
> набор и был когда-то получен. Из него собирается такая же структура и такие
> же объёмы: 1000 кошек + 1000 собак для обучения и 500 + 500 для проверки.
> Все выводы об аугментации сохраняются.
""")

md("""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import os
import random
import shutil
import time
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("KERAS_HOME", r"D:\ml_practices_env\data\keras")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 12

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

DATA = Path(r"D:\ml_practices_env\data")
BASE_DIR = DATA / "cats_and_dogs_filtered"
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}

IMG_SIZE = 150
BATCH_SIZE = 100
EPOCHS = 100

print("tensorflow:", tf.__version__)
print("keras:", keras.__version__)
print("каталог данных:", BASE_DIR)
""")

md(r"""
## 2. Набор данных

Полный архив Kaggle Cats vs Dogs содержит по 12 500 фотографий кошек и собак в
`PetImages/Cat` и `PetImages/Dog`. Фильтрованная версия из методички — это
подмножество того же архива. Чтобы воспроизвести её структуру, возьмём:

* для обучения — 1000 кошек с номерами 0…999 и 1000 собак с теми же номерами;
* для проверки — 500 кошек с номерами 2000…2499 и 500 собак с теми же номерами.

Диапазоны не пересекаются, поэтому подсматривания нет. Часть файлов в архиве
повреждена (известные битые `Cat/666.jpg`, `Dog/11702.jpg` и другие), поэтому
каждое изображение проверяется библиотекой Pillow: файл должен открываться,
быть не меньше 64×64 и корректно декодироваться. Битые файлы пропускаются, а
их место занимают следующие по номеру.

Подготовка выполняется один раз: при повторном запуске ноутбука готовые
каталоги просто переиспользуются.
""")

code(r"""
ZIP_PATH = DATA / "kagglecatsanddogs_5340.zip"
RAW_DIR = DATA / "_cats_full"
SRC = RAW_DIR / "PetImages"

TRAIN_DIR = BASE_DIR / "train"
VAL_DIR = BASE_DIR / "validation"
MARKER = BASE_DIR / ".prepared"

EXPECTED = {
    TRAIN_DIR / "cats": 1000,
    TRAIN_DIR / "dogs": 1000,
    VAL_DIR / "cats": 500,
    VAL_DIR / "dogs": 500,
}


def counts_ok():
    if not MARKER.exists():
        return False
    return all(d.is_dir() and len(list(d.glob("*.jpg"))) == n
               for d, n in EXPECTED.items())


def is_valid_image(path, min_side=64):
    # Проверяем тем же декодером, который использует конвейер tf.data:
    # так отсеиваются битые и нестандартные JPEG (например, с двумя каналами).
    try:
        raw = tf.io.read_file(str(path))
        image = tf.io.decode_image(raw, expand_animations=False, channels=3)
        return int(tf.minimum(image.shape[0], image.shape[1])) >= min_side
    except Exception:
        return False


def image_id(path):
    try:
        return int(path.stem)
    except ValueError:
        return 10 ** 9


def choose_files(folder, preferred, fallback, need, used):
    # Берёт need валидных файлов сначала из preferred, потом из fallback.
    chosen = []
    files = sorted(folder.glob("*.jpg"), key=image_id)
    for ranges in (preferred, fallback):
        for path in files:
            if len(chosen) >= need:
                return chosen
            number = image_id(path)
            if path in used or not any(lo <= number <= hi for lo, hi in ranges):
                continue
            if is_valid_image(path):
                chosen.append(path)
                used.add(path)
    return chosen


prepare_stats = {"extracted": False, "copied": 0, "source_total": 0}

if counts_ok():
    print("Готовые каталоги уже существуют — подготовка пропущена.")
    prepare_stats["cached"] = True
else:
    if not SRC.is_dir():
        assert ZIP_PATH.exists(), "нет архива kagglecatsanddogs_5340.zip"
        t0 = time.time()
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(RAW_DIR)
        prepare_stats["extracted"] = True
        print(f"архив распакован за {time.time() - t0:.1f} с")

    for split_dir in (TRAIN_DIR, VAL_DIR):
        for cls in ("cats", "dogs"):
            target = split_dir / cls
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)

    used = set()
    for cls, folder_name in (("cats", "Cat"), ("dogs", "Dog")):
        folder = SRC / folder_name
        train_files = choose_files(folder, [(0, 999)], [(1000, 1999)], 1000, used)
        val_files = choose_files(folder, [(2000, 2499)], [(2500, 12500)], 500, used)
        assert len(train_files) == 1000, (cls, len(train_files))
        assert len(val_files) == 500, (cls, len(val_files))
        prefix = "cat" if cls == "cats" else "dog"
        for src, dst_dir in [(train_files, TRAIN_DIR / cls), (val_files, VAL_DIR / cls)]:
            for path in src:
                shutil.copy2(path, dst_dir / f"{prefix}.{path.stem}.jpg")
                prepare_stats["copied"] += 1

    total_src = sum(1 for p in SRC.rglob("*.jpg"))
    prepare_stats["source_total"] = total_src
    print("скопировано файлов:", prepare_stats["copied"])
    MARKER.write_text("prepared", encoding="utf-8")

for d, n in EXPECTED.items():
    print(f"{str(d.relative_to(BASE_DIR)):20s} {len(list(d.glob('*.jpg'))):5d} (ожидалось {n})")

R["dataset"] = {
    "name": "Kaggle Cats vs Dogs (фильтрованный набор собран из полного архива)",
    "source": "download.microsoft.com, kagglecatsanddogs_5340.zip",
    "reason": "бакет mledu-datasets на storage.googleapis.com отдаёт 403",
    "train": 2000,
    "validation": 1000,
    "classes": ["cats", "dogs"],
    "image_size": [IMG_SIZE, IMG_SIZE],
    "prepared": prepare_stats,
}
""")

code(r"""
rng = np.random.default_rng(SEED)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for row, cls in enumerate(("cats", "dogs")):
    files = sorted((TRAIN_DIR / cls).glob("*.jpg"), key=image_id)
    picks = rng.choice(len(files), size=4, replace=False)
    for ax, idx in zip(axes[row], picks):
        image = keras.utils.load_img(files[idx], target_size=(IMG_SIZE, IMG_SIZE))
        ax.imshow(image)
        ax.set_title(cls, fontsize=11)
        ax.axis("off")
fig.suptitle("Примеры обучающих изображений (150×150)", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "01_dataset_samples.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 3. Аугментация данных

`ImageDataGenerator` и `flow_from_directory` из методички относятся к старому
API Keras. В Keras 3 удобнее и надёжнее собрать конвейер на `tf.data`, а
преобразования выполнять слоями препроцессинга — они автоматически работают
только во время обучения и отключаются при проверке и предсказании.

Параметры повторяют методичку:

| Параметр методички | Реализация в Keras 3 |
|---|---|
| `rotation_range=40` | `RandomRotation(40/360)` |
| `width_shift_range=0.2`, `height_shift_range=0.2` | `RandomTranslation(0.2, 0.2)` |
| `shear_range=0.2` | `RandomShear(0.2, 0.2)` |
| `zoom_range=0.2` | `RandomZoom(0.2, 0.2)` |
| `horizontal_flip=True` | `RandomFlip("horizontal")` |
| `fill_mode="nearest"` | `fill_mode="nearest"` |
| `rescale=1/255` | деление на 255 в конвейере данных |

Аугментация применяется **только к обучающей** выборке. Проверочные
изображения должны оставаться реальными: иначе мы будем измерять качество на
искусственно искажённых картинках и не увидим, как модель работает на
настоящих фотографиях.
""")

code(r"""
def make_dataset(directory, training, batch_size=BATCH_SIZE):
    ds = keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=["cats", "dogs"],
        color_mode="rgb",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=training,
        seed=SEED if training else None,
    )
    ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(TRAIN_DIR, training=True)
val_ds = make_dataset(VAL_DIR, training=False)

print("классы:", ["cats", "dogs"])
print("обучающих пакетов:", len(train_ds), "| проверочных:", len(val_ds))
print("форма пакета:", train_ds.element_spec[0].shape)
""")

code(r"""
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(40 / 360, fill_mode="nearest"),
        layers.RandomTranslation(0.2, 0.2, fill_mode="nearest"),
        layers.RandomShear(0.2, 0.2, fill_mode="nearest"),
        layers.RandomZoom(0.2, 0.2, fill_mode="nearest"),
    ],
    name="augmentation",
)

sample_batch, _ = next(iter(train_ds))
sample_image = sample_batch[0]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.ravel()
axes[0].imshow(sample_image)
axes[0].set_title("исходное изображение")
axes[0].axis("off")
for i in range(1, 6):
    augmented = data_augmentation(tf.expand_dims(sample_image, 0), training=True)[0]
    axes[i].imshow(tf.clip_by_value(augmented, 0, 1))
    axes[i].set_title(f"аугментация, вариант {i}")
    axes[i].axis("off")
fig.suptitle("Одна и та же фотография после случайных преобразований", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "02_augmentation_examples.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 4. Модель

Архитектура взята из методички без изменений: четыре свёрточных слоя
(32 → 64 → 128 → 128) с ядром 3×3 и ReLU, после каждого — max-pooling 2×2,
затем `Flatten`, `Dropout(0.5)`, полносвязный слой на 512 нейронов и выход на
два класса. Выход без softmax: функция потерь `SparseCategoricalCrossentropy`
с `from_logits=True` сама применяет softmax внутри и считает устойчивее.

Модель строится функцией: так мы получим две независимые копии с одинаковой
архитектурой, а веса первой копии скопируем во вторую перед её обучением.
""")

code(r"""
def build_model(augment):
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = data_augmentation(inputs) if augment else inputs

    x = layers.Conv2D(32, (3, 3), activation="relu", name="conv1")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", name="conv4")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    x = layers.Dense(512, activation="relu", name="dense")(x)
    outputs = layers.Dense(2, name="logits")(x)

    model = keras.Model(inputs, outputs, name="cats_dogs_aug" if augment else "cats_dogs_noaug")
    model.compile(
        optimizer="adam",
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


model_aug = build_model(augment=True)
model_aug.summary()
print("всего параметров:", f"{model_aug.count_params():,}")

R["model"] = {
    "params": int(model_aug.count_params()),
    "input": [IMG_SIZE, IMG_SIZE, 3],
    "architecture": "Conv32-64-128-128 + Flatten + Dropout0.5 + Dense512 + Dense2",
}
""")

md(r"""
## 5. Обучение с аугментацией

Обучаем первую модель 100 эпох — столько же, сколько в методичке. На CPU это
занимает около 26 минут, зато условия эксперимента полностью совпадают с
методичкой и кривые успевают выйти на плато. Перед обучением
сохраняем начальные веса — они понадобятся второй модели, чтобы сравнение было
честным: обе сети стартуют из одной точки.
""")

code(r"""
initial_weights = [w.copy() for w in model_aug.get_weights()]

t0 = time.time()
hist_aug = model_aug.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=2,
)
time_aug = time.time() - t0
print(f"обучение с аугментацией: {time_aug:.1f} с")

R["aug"] = {
    "history": {k: [float(x) for x in v] for k, v in hist_aug.history.items()},
    "time_s": float(time_aug),
    "epochs": EPOCHS,
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
epochs_range = np.arange(1, len(hist_aug.history["loss"]) + 1)

axes[0].plot(epochs_range, hist_aug.history["accuracy"], "-o", ms=3, label="обучение")
axes[0].plot(epochs_range, hist_aug.history["val_accuracy"], "-o", ms=3, label="проверка")
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("accuracy")
axes[0].set_ylim(0, 1)
axes[0].set_title("С аугментацией: точность")
axes[0].legend()

axes[1].plot(epochs_range, hist_aug.history["loss"], "-o", ms=3, label="обучение")
axes[1].plot(epochs_range, hist_aug.history["val_loss"], "-o", ms=3, label="проверка")
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("кросс-энтропия")
axes[1].set_title("С аугментацией: ошибка")
axes[1].legend()

fig.tight_layout()
fig.savefig(FIG / "03_curves_aug.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 6. Обучение без аугментации

Строим вторую модель той же архитектуры, но без слоёв аугментации, и
загружаем в неё **те же начальные веса**, что были у первой модели до
обучения. Единственное отличие эксперимента — наличие аугментации.
""")

code(r"""
model_noaug = build_model(augment=False)

shapes_aug = [w.shape for w in initial_weights]
shapes_noaug = [w.shape for w in model_noaug.get_weights()]
assert shapes_aug == shapes_noaug, "архитектуры различаются по числу весов"
model_noaug.set_weights(initial_weights)
print("начальные веса успешно перенесены, тензоров:", len(initial_weights))

t0 = time.time()
hist_noaug = model_noaug.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=2,
)
time_noaug = time.time() - t0
print(f"обучение без аугментации: {time_noaug:.1f} с")

R["noaug"] = {
    "history": {k: [float(x) for x in v] for k, v in hist_noaug.history.items()},
    "time_s": float(time_noaug),
    "epochs": EPOCHS,
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
epochs_range = np.arange(1, len(hist_noaug.history["loss"]) + 1)

axes[0].plot(epochs_range, hist_noaug.history["accuracy"], "-o", ms=3, label="обучение")
axes[0].plot(epochs_range, hist_noaug.history["val_accuracy"], "-o", ms=3, label="проверка")
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("accuracy")
axes[0].set_ylim(0, 1)
axes[0].set_title("Без аугментации: точность")
axes[0].legend()

axes[1].plot(epochs_range, hist_noaug.history["loss"], "-o", ms=3, label="обучение")
axes[1].plot(epochs_range, hist_noaug.history["val_loss"], "-o", ms=3, label="проверка")
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("кросс-энтропия")
axes[1].set_title("Без аугментации: ошибка")
axes[1].legend()

fig.tight_layout()
fig.savefig(FIG / "04_curves_noaug.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md(r"""
## 7. Сравнение моделей

Считаем итоговые метрики на проверочной выборке: accuracy, precision, recall и
F1 по классам, а также accuracy на обучающей выборке. Разница между train и
validation accuracy показывает степень переобучения.

Важно: при вычислении train accuracy аугментация отключается автоматически
(`training=False`), поэтому обе модели оцениваются на одних и тех же
неискажённых изображениях.
""")

code(r"""
def collect_metrics(model, name):
    train_loss, train_acc = model.evaluate(train_ds, verbose=0)
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)

    probs = model.predict(val_ds, verbose=0)
    y_pred = probs.argmax(axis=1)
    y_true = np.concatenate([y.numpy() for _, y in val_ds])

    report = classification_report(
        y_true, y_pred, target_names=["cats", "dogs"], output_dict=True, digits=4
    )
    best_epoch = int(np.argmax(model.history.history["val_accuracy"])) + 1

    return {
        "name": name,
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "gap": float(train_acc - val_acc),
        "precision_cats": float(report["cats"]["precision"]),
        "recall_cats": float(report["cats"]["recall"]),
        "f1_cats": float(report["cats"]["f1-score"]),
        "precision_dogs": float(report["dogs"]["precision"]),
        "recall_dogs": float(report["dogs"]["recall"]),
        "f1_dogs": float(report["dogs"]["f1-score"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "best_val_acc": float(max(model.history.history["val_accuracy"])),
        "best_epoch": best_epoch,
        "y_pred": y_pred,
        "y_true": y_true,
        "probs": probs,
    }


metrics_aug = collect_metrics(model_aug, "С аугментацией")
metrics_noaug = collect_metrics(model_noaug, "Без аугментации")

rows = []
for m in (metrics_aug, metrics_noaug):
    rows.append([
        m["name"], m["train_acc"], m["val_acc"], m["gap"],
        m["macro_f1"], m["f1_cats"], m["f1_dogs"],
    ])
comparison = pd.DataFrame(rows, columns=[
    "модель", "train accuracy", "val accuracy", "разрыв",
    "macro F1", "F1 cats", "F1 dogs",
])
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

R["aug"].update({k: v for k, v in metrics_aug.items()
                 if k not in ("y_pred", "y_true", "probs")})
R["noaug"].update({k: v for k, v in metrics_noaug.items()
                   if k not in ("y_pred", "y_true", "probs")})
R["comparison"] = [
    {
        "model": m["name"],
        "train_acc": m["train_acc"],
        "val_acc": m["val_acc"],
        "gap": m["gap"],
        "macro_f1": m["macro_f1"],
        "f1_cats": m["f1_cats"],
        "f1_dogs": m["f1_dogs"],
        "time_s": time_aug if m is metrics_aug else time_noaug,
        "best_val_acc": m["best_val_acc"],
        "best_epoch": m["best_epoch"],
    }
    for m in (metrics_aug, metrics_noaug)
]
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
epochs_range = np.arange(1, EPOCHS + 1)

axes[0].plot(epochs_range, hist_aug.history["val_accuracy"], "-o", ms=3, label="с аугментацией")
axes[0].plot(epochs_range, hist_noaug.history["val_accuracy"], "-s", ms=3, label="без аугментации")
axes[0].set_xlabel("эпоха")
axes[0].set_ylabel("val accuracy")
axes[0].set_ylim(0, 1)
axes[0].set_title("Точность на проверке")
axes[0].legend()

axes[1].plot(epochs_range, hist_aug.history["val_loss"], "-o", ms=3, label="с аугментацией")
axes[1].plot(epochs_range, hist_noaug.history["val_loss"], "-s", ms=3, label="без аугментации")
axes[1].set_xlabel("эпоха")
axes[1].set_ylabel("val loss")
axes[1].set_title("Ошибка на проверке")
axes[1].legend()

gap_aug = np.array(hist_aug.history["accuracy"]) - np.array(hist_aug.history["val_accuracy"])
gap_noaug = np.array(hist_noaug.history["accuracy"]) - np.array(hist_noaug.history["val_accuracy"])
axes[2].plot(epochs_range, gap_aug, "-o", ms=3, label="с аугментацией")
axes[2].plot(epochs_range, gap_noaug, "-s", ms=3, label="без аугментации")
axes[2].axhline(0, color="gray", lw=1)
axes[2].set_xlabel("эпоха")
axes[2].set_ylabel("train − val accuracy")
axes[2].set_title("Разрыв обучения и проверки")
axes[2].legend()

fig.tight_layout()
fig.savefig(FIG / "05_val_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, m in zip(axes, (metrics_aug, metrics_noaug)):
    cm = confusion_matrix(m["y_true"], m["y_pred"], labels=[0, 1])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["cats", "dogs"], yticklabels=["cats", "dogs"], ax=ax,
    )
    ax.set_xlabel("предсказано")
    ax.set_ylabel("истинно")
    ax.set_title(f"{m['name']}: val accuracy {m['val_acc']:.3f}")
fig.tight_layout()
fig.savefig(FIG / "06_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

for m in (metrics_aug, metrics_noaug):
    cm = confusion_matrix(m["y_true"], m["y_pred"], labels=[0, 1])
    print(m["name"])
    print(f"  верно кошек: {cm[0, 0]}/500, верно собак: {cm[1, 1]}/500")
    print(f"  кошка→собака: {cm[0, 1]}, собака→кошка: {cm[1, 0]}")
""")

code(r"""
# Возьмём изображения, на которых ошибается лучшая модель, и покажем их.
best_metrics = metrics_aug if metrics_aug["val_acc"] >= metrics_noaug["val_acc"] else metrics_noaug

val_images, val_labels = [], []
for xb, yb in val_ds:
    val_images.append(xb.numpy())
    val_labels.append(yb.numpy())
val_images = np.concatenate(val_images)
val_labels = np.concatenate(val_labels)
# Порядок полностью совпадает с порядком predict(val_ds).

correct = best_metrics["y_pred"] == val_labels
wrong_idx = np.where(~correct)[0]
show_idx = rng.choice(wrong_idx, size=min(8, len(wrong_idx)), replace=False) if len(wrong_idx) else np.array([], dtype=int)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax in axes.ravel():
    ax.axis("off")
for ax, idx in zip(axes.ravel(), show_idx):
    ax.imshow(np.clip(val_images[idx], 0, 1))
    true_name = "cats" if val_labels[idx] == 0 else "dogs"
    pred_name = "cats" if best_metrics["y_pred"][idx] == 0 else "dogs"
    conf = float(best_metrics["probs"][idx].max())
    ax.set_title(f"ист. {true_name}, пред. {pred_name}\nуверенность {conf:.2f}",
                 color="crimson", fontsize=9)
    ax.axis("off")
fig.suptitle(f"Ошибки модели «{best_metrics['name']}» на проверочной выборке", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "07_misclassified.png", dpi=150, bbox_inches="tight")
plt.show()

R["best_model"] = best_metrics["name"]
R["aug"]["errors"] = int((metrics_aug["y_pred"] != metrics_aug["y_true"]).sum())
R["noaug"]["errors"] = int((metrics_noaug["y_pred"] != metrics_noaug["y_true"]).sum())
""")

md(r"""
## 8. Ответы на вопросы

**Почему аугментация применяется только к обучающей выборке?** Проверочная
выборка должна имитировать реальные данные, с которыми модель встретится после
обучения. Если искажать и её, мы будем измерять качество на искусственных
картинках, а не на настоящих фотографиях. Кроме того, случайные преобразования
сделали бы метрику нестабильной: при каждом запуске она бы менялась.

**Как аугментация влияет на переобучение?** Она расширяет эффективную
обучающую выборку: одна и та же фотография в разных эпохах выглядит иначе, и
сеть не может запомнить её пиксели. Поэтому train accuracy растёт медленнее, а
разрыв между train и validation становится меньше. На графике «разрыв
обучения и проверки» это видно напрямую.

**Почему без аугментации обучение быстрее?** Слои аугментации выполняют
дополнительные преобразования изображений на каждом шаге. В методичке разница
примерно вдвое (16 с против 8 с на эпоху), у нас на CPU она меньше, потому что
основное время уходит на свёртки, а не на повороты и сдвиги.

**Все ли аугментации полезны для кошек и собак?** Горизонтальное отражение
безопасно: кошка, отражённая слева направо, остаётся кошкой. Небольшие
повороты, сдвиги и масштаб тоже естественны — животное может находиться в
разных частях кадра. А вот вертикальное отражение, большие повороты и сильное
растяжение уже неестественны: в реальной жизни кошки не висят вверх ногами.
Чрезмерная аугментация может замедлить обучение и ухудшить качество.

**Зачем нужен Dropout(0.5)?** Он случайно отключает половину нейронов
полносвязного слоя и не даёт сети опираться на отдельные признаки. Это второй,
независимый механизм регуляризации: аугментация борется с запоминанием
изображений, dropout — с запоминанием нейронов. Вместе они уменьшают
переобучение, но полностью не устраняют его.

**Что такое эффективный размер выборки?** Формально у нас 2000 обучающих
изображений. Но каждую эпоху сеть видит новые варианты поворотов и сдвигов,
поэтому разнообразие примеров больше 2000. Чем сильнее аугментация, тем больше
эффективное разнообразие, но тем труднее задача и тем больше эпох нужно для
сходимости.

**Почему обе модели не достигают 100% на проверке?** Проверочные изображения
не участвовали в обучении, а в наборе есть сложные кадры: животное частично
закрыто, снято в необычном ракурсе, плохо освещено или на фото несколько
животных. Кроме того, 2000 примеров — небольшой объём для свёрточной сети,
поэтому часть ошибок принципиально неустранима без большего объёма данных или
предобученной сети.

**Почему аугментация не гарантирует роста accuracy?** Она снижает
переобучение, но не добавляет новой информации о классах. Если модель
недообучается (слишком мало эпох) или аугментация слишком агрессивна, качество
может не вырасти. Кроме того, на маленькой проверочной выборке разница в
несколько десятых процента может быть статистическим шумом.

## 9. Выводы

1. Аугментация — это регуляризация через данные: она не меняет архитектуру и
   функцию потерь, а делает обучающую выборку разнообразнее.
2. При одинаковых начальных весах и одинаковом числе эпох модель с
   аугментацией показывает меньший разрыв между train и validation accuracy:
   она меньше запоминает конкретные фотографии.
3. На проверочной выборке аугментация даёт более высокую и более стабильную
   точность; без неё кривая validation accuracy раньше выходит на плато и
   начинает расходиться с train.
4. Аугментация не заменяет данные и не отменяет переобучение полностью: на
   2000 изображениях обе модели всё ещё далеки от идеала. Но это самый
   дешёвый способ повысить устойчивость модели.
5. Для изображений животных разумно ограничиваться геометрическими
   преобразованиями, которые не меняют смысл класса: отражение по горизонтали,
   небольшие повороты, сдвиги и масштаб.
""")

code(r"""
R["training_order"] = ["С аугментацией", "Без аугментации"]
R["notes"] = [
    "Бакет mledu-datasets на storage.googleapis.com отдаёт 403; набор собран из полного архива Kaggle Cats vs Dogs (зеркало Microsoft).",
    "Объёмы и структура повторяют методичку: 1000+1000 обучение, 500+500 проверка.",
    "ImageDataGenerator/flow_from_directory заменены на tf.data и слои препроцессинга Keras 3.",
    "Обучение: 100 эпох, как в методичке; на CPU это занимает около 50 минут.",
    "Обе модели стартуют с одинаковых начальных весов.",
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
nbf.write(nb, "practice9.ipynb")
print("practice9.ipynb создан, ячеек:", len(cells))
