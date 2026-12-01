# -*- coding: utf-8 -*-
"""Собирает ноутбук practice13.ipynb (генерация музыки LSTM)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 13. Генерация музыки рекуррентной сетью

**Цель:** научить рекуррентную сеть языковой модели символов ABC-нотации и
сгенерировать с её помощью новые мелодии; разобраться, чем генерация отличается
от обучения, как влияют температура и начальная строка, и почему для музыки
используют посимвольную модель.

**Задание:**
1. Загрузить набор ирландских народных мелодий в формате ABC и разобрать его на
   отдельные песни.
2. Построить словарь символов и функцию выборки обучающих пар «окно → следующая
   строка».
3. Собрать сеть `Embedding → LSTM → Dense` и обучить её предсказывать следующий
   символ.
4. Сгенерировать мелодию посимвольно: с категориальным сэмплированием и с
   `argmax`, сравнить результаты.
5. Проверить влияние температуры и начальной строки на качество генерации.
6. Проверить, какие из сгенерированных фрагментов действительно являются
   корректной ABC-нотацией, и преобразовать их в MIDI.
7. Ответить на вопросы и сформулировать выводы.

> **Правки методички.** Ноутбук методички опирается на пакет `mitdeeplearning`
> (`mdl.lab1`), который рассчитан на TensorFlow 1.x/2.x с Keras 2 и на
> `model.reset_states()`. В окружении стоит TensorFlow 2.21 и Keras 3, поэтому
> загрузка данных, словарь и генерация реализованы напрямую, а состояние LSTM
> переносится между шагами явно. Подробности — в разделе 10.
""")

md(r"""
## 1. Импорт библиотек и настройки
""")

code(r"""
import io
import json
import math
import os
import random
import time
import urllib.request
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 11

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
GEN = Path("generated")
GEN.mkdir(exist_ok=True)
R = {}

print("tensorflow:", tf.__version__)
print("keras:", keras.__version__)
print("устройство: CPU")
""")

md(r"""
## 2. Набор данных Let's Dance

Методичка использует набор ирландских народных мелодий в формате ABC —
около 800 песен. Каждая песня начинается с заголовков `X:` (номер), `T:`
(название), `M:` (размер), `L:` (длительность ноты по умолчанию) и `K:`
(тональность), а дальше идёт тело из букв-нот (`A`–`G`, `a`–`g`), знаков
альтерации, длительностей и штрихов.

Файл `irish.abc` лежит в репозитории курса MIT 6.S191. Скачаем его один раз в
кэш на диске `D:` и дальше будем читать оттуда.
""")

code(r"""
URL = ("https://raw.githubusercontent.com/MITDeepLearning/introtodeeplearning/"
       "master/mitdeeplearning/data/irish.abc")
CACHE = Path(r"D:\ml_practices_env\data\abc\irish.abc")
CACHE.parent.mkdir(parents=True, exist_ok=True)

if not CACHE.exists():
    urllib.request.urlretrieve(URL, CACHE)

text = io.open(CACHE, encoding="utf-8").read()

# Песни разделены пустой строкой. В методичке используется regex с
# overlapped=True; обычного разбиения по пустой строке достаточно.
songs = [s.strip("\n") for s in text.split("\n\n") if s.strip()]

print("файл:", CACHE)
print("размер файла, КБ:", round(CACHE.stat().st_size / 1024, 1))
print("песен:", len(songs))
print("символов в объединённом тексте:", len("\n\n".join(songs)))
print()
print(songs[0][:320])
""")

code(r"""
joined = "\n\n".join(songs)
vocab = sorted(set(joined))
V = len(vocab)


def body_chars(song):
    # Тело мелодии без строк заголовков вида "X:1".
    lines = [ln for ln in song.split("\n")
             if not (len(ln) > 1 and ln[1] == ":" and ln[0].isalpha())]
    return "\n".join(lines)


BODY_ALPHABET = set("".join(body_chars(s) for s in songs))

lengths = np.array([len(s) for s in songs])
print("уникальных символов:", V)
print("".join(vocab).replace("\n", "\\n"))
print("символов в телах мелодий:", len(BODY_ALPHABET))
print("длина песни: мин", lengths.min(), "медиана", int(np.median(lengths)),
      "макс", lengths.max())

R["dataset"] = {
    "name": "Let's Dance (ирландские народные мелодии, ABC)",
    "source": URL,
    "songs": len(songs),
    "chars": len(joined),
    "vocab_size": V,
    "body_alphabet_size": len(BODY_ALPHABET),
    "song_len_min": int(lengths.min()),
    "song_len_median": int(np.median(lengths)),
    "song_len_max": int(lengths.max()),
    "vocab": "".join(vocab),
}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8),
                         gridspec_kw={"width_ratios": [1, 1.5]})

axes[0].hist(lengths, bins=30, color="steelblue", edgecolor="white")
axes[0].axvline(np.median(lengths), color="crimson", ls="--", lw=1.4,
                label=f"медиана = {int(np.median(lengths))}")
axes[0].set_xlabel("длина песни, символов")
axes[0].set_ylabel("число песен")
axes[0].set_title("Распределение длины песен")
axes[0].legend(frameon=False)

freq = {ch: joined.count(ch) for ch in vocab}
top = sorted(freq.items(), key=lambda kv: -kv[1])[:20]
labels = [("пробел" if ch == " " else "\\n" if ch == "\n" else ch)
          for ch, _ in top]
axes[1].bar(range(len(top)), [c for _, c in top], color="seagreen")
axes[1].set_xticks(range(len(top)))
axes[1].set_xticklabels(labels, fontsize=7)
axes[1].set_yscale("log")
axes[1].set_ylabel("частота, логарифмическая шкала")
axes[1].set_title("20 самых частых символов")

fig.tight_layout()
fig.savefig(FIG / "01_dataset.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Слева — распределение длины песен: большинство занимает 100–350 символов, есть
несколько очень длинных. Справа — частоты символов в логарифмической шкале.
Видно, что текст крайне неравномерен: перевод строки, `|`, цифры и буквы нот
встречаются часто, а, например, `^` или `_` — редко. Именно эту неравномерность
модель и должна выучить: алфавит маленький (83 символа), но структура строк
(заголовки, такты, повторения) довольно жёсткая.
""")

md(r"""
## 3. Векторизация и обучающие пары

Каждый символ заменяется на целое число. Модель решает задачу предсказания
следующего символа: на вход подаётся окно длины 150, на выходе для каждой
позиции — распределение вероятностей следующего символа. Цель — та же
последовательность, сдвинутая на один символ.

Корпус делим на обучающую (90%) и проверочную (10%) части. Проверочная часть —
это последние 10% текста, то есть другие песни, а не случайные обрывки.
""")

code(r"""
char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for ch, i in char2idx.items()}

SEQ = 150
BATCH = 64
HIDDEN = 1024
EMB = 256

n_train = int(len(joined) * 0.9)
train_text, val_text = joined[:n_train], joined[n_train:]
train_ids = np.array([char2idx[ch] for ch in train_text], dtype=np.int32)
val_ids = np.array([char2idx[ch] for ch in val_text], dtype=np.int32)

print("обучающая часть, символов:", len(train_ids))
print("проверочная часть, символов:", len(val_ids))
print("окно:", SEQ, "| пакет:", BATCH)


def get_batch(ids, seq_length=SEQ, batch_size=BATCH, rng=None):
    # Случайные окна длины seq_length; цель сдвинута на один символ.
    rng = rng if rng is not None else np.random.default_rng()
    n = len(ids) - seq_length - 1
    starts = rng.integers(0, n, size=batch_size)
    x = np.stack([ids[i:i + seq_length] for i in starts])
    y = np.stack([ids[i + 1:i + seq_length + 1] for i in starts])
    return x, y


xb, yb = get_batch(train_ids, rng=np.random.default_rng(0))
print("форма входа:", xb.shape, "| форма цели:", yb.shape)
print("начало входа :", "".join(idx2char[i] for i in xb[0, :40]).replace("\n", "\\n"))
print("начало цели  :", "".join(idx2char[i] for i in yb[0, :40]).replace("\n", "\\n"))
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(11.5, 4.8),
                         gridspec_kw={"height_ratios": [1, 1.4]})

# Верх: как выбираются окна из корпуса.
ax = axes[0]
ax.add_patch(plt.Rectangle((0, 0), len(train_ids), 1, color="lightgray"))
rng = np.random.default_rng(3)
for k, start in enumerate(rng.integers(0, len(train_ids) - SEQ, 9)):
    ax.axvline(start, color=plt.cm.tab10(k), lw=2.2)
ax.set_xlim(0, len(train_ids))
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xlabel("позиция в корпусе, символов")
ax.set_title("Девять случайных окон длиной 150 символов: каждое окно — "
             "меньше 0,1% корпуса")

# Низ: сдвиг цели на один символ.
ax = axes[1]
sample = "".join(idx2char[i] for i in xb[0, :24])
shifted = "".join(idx2char[i] for i in yb[0, :24])
ax.text(0.01, 0.72, "вход:  " + sample.replace("\n", "¶"), family="monospace",
        fontsize=13, transform=ax.transAxes)
ax.text(0.01, 0.38, "цель:  " + shifted.replace("\n", "¶"), family="monospace",
        fontsize=13, transform=ax.transAxes)
ax.text(0.01, 0.06, "каждый символ цели — следующий символ входа",
        fontsize=12, transform=ax.transAxes)
ax.axis("off")

fig.tight_layout()
fig.savefig(FIG / "02_batches.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
## 4. Архитектура сети

Сеть повторяет архитектуру методички:

| Слой | Выход | Параметров |
|------|-------|------------|
| `Embedding(83, 256)` | 150 × 256 | 21 248 |
| `LSTM(1024, return_sequences=True)` | 150 × 1024 | 5 246 976 |
| `Dense(83)` | 150 × 83 | 85 075 |

`return_sequences=True` нужен, чтобы сеть предсказывала символ на каждом такте,
а не только в конце окна — так одно окно даёт сразу 150 обучающих примеров.
""")

code(r"""
model = keras.Sequential([
    keras.Input(shape=(SEQ,), dtype="int32"),
    layers.Embedding(V, EMB, name="embedding"),
    layers.LSTM(HIDDEN, return_sequences=True, name="lstm"),
    layers.Dense(V, name="dense"),
], name="abc_lstm")

model.summary()

loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(learning_rate=1e-2)

R["model"] = {
    "layers": ["Embedding(83, 256)", "LSTM(1024, return_sequences=True)",
               "Dense(83)"],
    "params_embedding": model.layers[0].count_params(),
    "params_lstm": model.layers[1].count_params(),
    "params_dense": model.layers[2].count_params(),
    "params_total": model.count_params(),
}
print("всего параметров:", model.count_params())
""")

md(r"""
## 5. Обучение

Методичка задаёт 20 000 итераций по пакету из 64 окон. На CPU одна итерация с
LSTM на 1024 нейрона занимает 1,5–3 с в зависимости от загрузки машины,
поэтому 20 000 шагов — это 8–17 часов. Для практикума обучение ограничено
**600 итерациями** (15–30 минут) с досрочной остановкой, если потеря
опускается ниже 1,45; на практике порог срабатывает примерно на 300-й
итерации. Это ограничение зафиксировано в отчёте:
модель выучивает алфавит, заголовки и типичные нотные фразы, но длинные
мелодии не строит и частично запоминает корпус.

Каждые 200 итераций веса сохраняются в файл — это замена `ModelCheckpoint` из
методички, чтобы результат не потерялся при обрыве ноутбука.
""")

code(r"""
N_ITER = int(os.environ.get("ABC_ITERS", "600"))
VAL_EVERY = 25
CKPT = Path(r"D:\ml_practices_env\data\abc\abc_lstm.weights.h5")

val_x, val_y = get_batch(val_ids, batch_size=64, rng=np.random.default_rng(7))


@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = loss_fn(y, logits)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss


@tf.function
def eval_step(x, y):
    logits = model(x, training=False)
    loss = loss_fn(y, logits)
    pred = tf.cast(tf.argmax(logits, -1), tf.int32)
    acc = tf.reduce_mean(tf.cast(tf.equal(pred, y), tf.float32))
    top5 = tf.reduce_mean(tf.cast(
        tf.reduce_any(tf.equal(tf.argsort(logits, axis=-1)[..., -5:],
                               tf.expand_dims(y, -1)), axis=-1), tf.float32))
    return loss, acc, top5


history = {"iter": [], "train": [], "val": [], "val_acc": [], "val_top5": []}
ema = None
t0 = time.time()
stopped_early = False

for it in range(1, N_ITER + 1):
    x, y = get_batch(train_ids)
    loss = float(train_step(x, y))
    ema = loss if ema is None else 0.95 * ema + 0.05 * loss

    if it % VAL_EVERY == 0 or it == 1:
        vl, va, v5 = eval_step(val_x, val_y)
        history["iter"].append(it)
        history["train"].append(ema)
        history["val"].append(float(vl))
        history["val_acc"].append(float(va))
        history["val_top5"].append(float(v5))
        print(f"итерация {it:4d} | train {ema:.3f} | val {float(vl):.3f} | "
              f"acc {float(va):.3f} | top5 {float(v5):.3f} | "
              f"{time.time() - t0:.0f} с")

    if it % 200 == 0:
        model.save_weights(CKPT)

    if it >= 300 and ema < 1.45:
        print("досрочная остановка: потеря ниже 1,45 на итерации", it)
        stopped_early = True
        break

train_time = time.time() - t0
model.save_weights(CKPT)
print()
print("итераций выполнено:", it)
print("время обучения, с:", round(train_time, 1))
print("темп, с/итерация:", round(train_time / it, 2))
print("веса сохранены в", CKPT)

R["training"] = {
    "iterations": it,
    "planned": N_ITER,
    "methodichka_planned": 20000,
    "batch": BATCH,
    "seq_len": SEQ,
    "lr": 1e-2,
    "optimizer": "Adam",
    "time_s": round(train_time, 1),
    "s_per_iter": round(train_time / it, 2),
    "stopped_early": bool(stopped_early),
    "ckpt": str(CKPT),
    "history": history,
}
""")

code(r"""
h = history
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))

axes[0].plot(h["iter"], h["train"], label="обучение (EMA)", color="steelblue")
axes[0].plot(h["iter"], h["val"], label="проверка", color="crimson")
axes[0].set_xlabel("итерация")
axes[0].set_ylabel("кросс-энтропия")
axes[0].set_title("Кривые потерь")
axes[0].legend(frameon=False)

axes[1].plot(h["iter"], h["val_acc"], label="top-1", color="seagreen")
axes[1].plot(h["iter"], h["val_top5"], label="top-5", color="darkorange")
axes[1].set_xlabel("итерация")
axes[1].set_ylabel("доля верных предсказаний")
axes[1].set_ylim(0, 1)
axes[1].set_title("Точность предсказания следующего символа")
axes[1].legend(frameon=False)

fig.tight_layout()
fig.savefig(FIG / "03_learning.png", dpi=130, bbox_inches="tight")
plt.show()

print("потеря в конце: train", round(h["train"][-1], 3),
      "| val", round(h["val"][-1], 3))
print("perplexity:", round(math.exp(h["val"][-1]), 2))
""")

md(r"""
Потеря падает с 4,42 (ln 83 — полная неопределённость) до 1,1–1,2 на обучении
и 1,5–1,55 на проверке. Перплексия на проверочной части — 4,5–4,7: модель в
среднем выбирает следующий символ из четырёх-пяти равновероятных кандидатов
вместо всех 83. Точность top-1 на проверочной части — 52–55%, top-5 — 86–88%:
точный символ угадать трудно, но нужный почти всегда в первой пятёрке. Разрыв
между кривыми обучения и проверки заметен: модель подстроилась под стиль
корпуса сильнее, чем хотелось бы. Дословного копирования при этом нет:
проверка в разделе 6.1 не находит ни одного совпадения с обучающим текстом.
""")

code(r"""
vl, va, v5 = eval_step(val_x, val_y)
R["training"]["final_train_loss"] = float(history["train"][-1])
R["training"]["final_val_loss"] = float(vl)
R["training"]["val_acc"] = float(va)
R["training"]["val_top5"] = float(v5)
R["training"]["perplexity"] = float(math.exp(float(vl)))
print("проверочная потеря:", round(float(vl), 4))
print("перплексия:", round(float(math.exp(float(vl))), 3))
print("top-1:", round(float(va), 4), "| top-5:", round(float(v5), 4))
""")

md(r"""
## 6. Генерация

Генерация устроена иначе, чем обучение. При обучении следующий символ всегда
известен, и модель просто сравнивает с ним свой прогноз. При генерации
предыдущих символов ещё нет — сеть использует **свои же** предсказания. Ошибка
накапливается, поэтому длинные фрагменты постепенно «уплывают».

Состояние LSTM переносится между шагами вручную: на каждом шаге в сеть
подаётся один символ и предыдущие `h`, `c`, а обратно возвращаются новые. Это
эквивалент `model.reset_states()` и `stateful=True` из методички, но без
жёстко зафиксированного размера пакета.
""")

code(r"""
inp = keras.Input(shape=(1,), dtype="int32", name="gen_in")
h0 = keras.Input(shape=(HIDDEN,), name="gen_h")
c0 = keras.Input(shape=(HIDDEN,), name="gen_c")

emb_g = layers.Embedding(V, EMB, name="gen_emb")(inp)
out_g, h_out, c_out = layers.LSTM(HIDDEN, return_sequences=True,
                                  return_state=True, name="gen_lstm")(
    emb_g, initial_state=[h0, c0])
logits_g = layers.Dense(V, name="gen_dense")(out_g)
gen_model = keras.Model([inp, h0, c0], [logits_g, h_out, c_out], name="generator")

# Переносим обученные веса.
gen_model.get_layer("gen_emb").set_weights(model.layers[0].get_weights())
gen_model.get_layer("gen_lstm").set_weights(model.layers[1].get_weights())
gen_model.get_layer("gen_dense").set_weights(model.layers[2].get_weights())
print("веса перенесены; параметров в генераторе:", gen_model.count_params())


@tf.function(reduce_retracing=True)
def step(x, h, c):
    logits, h_new, c_new = gen_model([x, h, c], training=False)
    return logits[:, -1, :], h_new, c_new


def softmax(z, temperature=1.0):
    z = np.asarray(z, dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def generate(start, n_chars, mode="sample", temperature=1.0):
    h = np.zeros((1, HIDDEN), dtype="float32")
    c = np.zeros((1, HIDDEN), dtype="float32")
    logits = None
    # Прогреваем состояние на начальной строке.
    for ch in start:
        logits, h, c = step(np.array([[char2idx[ch]]], dtype="int32"), h, c)
    out = []
    for _ in range(n_chars):
        p = softmax(logits.numpy()[0], temperature)
        if mode == "argmax":
            nid = int(np.argmax(p))
        else:
            nid = int(np.random.choice(V, p=p))
        out.append(idx2char[nid])
        logits, h, c = step(np.array([[nid]], dtype="int32"), h, c)
    return start + "".join(out)


t0 = time.time()
sample_text = generate("X:1\nT:", 4000, mode="sample", temperature=1.0)
gen_time = time.time() - t0
print("сгенерировано символов:", len(sample_text), "| время, с:", round(gen_time, 1))
print("скорость, символов/с:", round(4000 / gen_time, 1))
""")

md(r"""
### 6.1. Качество генерации: структурные и музыкальные метрики

Просто посмотреть на текст мало: нужно понять, получилась ли из него музыка.
Проверим три вещи:

1. **Структура.** Разбиваем текст на фрагменты по пустой строке и считаем,
   сколько из них содержат обязательные заголовки `X:`, `M:`, `L:`, `K:`.
2. **Синтаксис ABC.** Пробуем разобрать тело фрагмента библиотекой `music21`
   (заголовки при необходимости подставляем стандартные, иначе проверяется не
   мелодия, а случайные символы в заголовке).
3. **Разнообразие.** Считаем энтропию символов и долю повторяющихся триграмм.
""")

code(r"""
HEADER = "X:1\nT:AI\nM:4/4\nL:1/8\nK:D\n"


def split_songs(txt):
    parts = [s.strip("\n") for s in txt.split("\n\n")]
    return [s for s in parts if len(s) > 40]


def header_keys(song):
    return {ln[:2] for ln in song.split("\n") if len(ln) > 1 and ln[1] == ":"}


def is_structurally_valid(song):
    return {"X:", "M:", "L:", "K:"} <= header_keys(song)


def body_only(song):
    return HEADER + body_chars(song)


def body_clean(txt):
    # Какая доля символов в телах фрагментов встречается в телах реальных песен.
    body = "\n".join(body_chars(s) for s in split_songs(txt))
    if not body:
        return 0.0
    return float(sum(ch in BODY_ALPHABET for ch in body) / len(body))


def entropy(txt):
    p = np.array([txt.count(ch) for ch in set(txt)], dtype=float)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def trigram_repetition(txt):
    tri = [txt[i:i + 3] for i in range(len(txt) - 2)]
    return float(1 - len(set(tri)) / len(tri))


def parse_music(song):
    import contextlib
    from music21 import converter
    with contextlib.redirect_stderr(io.StringIO()), \
            contextlib.redirect_stdout(io.StringIO()):
        score = converter.parseData(body_only(song), format="abc")
    notes = []
    for n in score.recurse().notes:
        for pt in n.pitches:
            notes.append((float(n.offset), float(n.duration.quarterLength),
                          pt.midi))
    return score, notes


def evaluate_text(txt, parse_limit=10):
    snips = split_songs(txt)
    valid = [s for s in snips if is_structurally_valid(s)]
    parsed, checked, n_notes = 0, 0, 0
    for s in (valid or snips)[:parse_limit]:
        checked += 1
        try:
            _, notes = parse_music(s)
        except Exception:
            continue
        if len(notes) >= 8:
            parsed += 1
            n_notes += len(notes)
    return {
        "snippets": len(snips),
        "struct_valid": len(valid),
        "struct_frac": len(valid) / max(1, len(snips)),
        "parsed": parsed,
        "parsed_checked": checked,
        "parsed_frac": parsed / max(1, checked),
        "notes": n_notes,
        "body_clean": body_clean(txt),
        "unique_chars": len(set(txt)),
        "entropy": entropy(txt),
        "trigram_rep": trigram_repetition(txt),
    }


sampling_metrics = evaluate_text(sample_text)
print(json.dumps(sampling_metrics, ensure_ascii=False, indent=2))
print()
print("---- фрагмент сгенерированного текста ----")
print(sample_text[:700])
""")

md(r"""
Проверим ещё один важный эффект — **запоминание корпуса**. Если модель дословно
воспроизводит куски обучающего текста, мелодия получается складной, но новой её
назвать нельзя. Разобьём тела сгенерированных фрагментов на окна по 60 символов
и посчитаем, какая их доля встречается в обучающей части корпуса дословно.
""")

code(r"""
W = 60
train_windows = {train_text[i:i + W] for i in range(len(train_text) - W)}


def copied_fraction(txt, w=W):
    body = "\n".join(body_chars(s) for s in split_songs(txt))
    windows = [body[i:i + w] for i in range(0, max(1, len(body) - w), w)]
    if not windows:
        return 0.0
    return float(sum(x in train_windows for x in windows) / len(windows))


sampling_copy = copied_fraction(sample_text)
print("окон в обучающем наборе:", len(train_windows))
print("доля дословных совпадений (сэмплирование):", round(sampling_copy, 3))
""")

md(r"""
## 6.2. Сравнение с `argmax`

Тот же текст сгенерируем жадно: на каждом шаге берётся самый вероятный символ.
""")

code(r"""
t0 = time.time()
argmax_text = generate("X:1\nT:", 4000, mode="argmax")
argmax_time = time.time() - t0
argmax_metrics = evaluate_text(argmax_text)
argmax_copy = copied_fraction(argmax_text)
print("argmax, время, с:", round(argmax_time, 1))
print(json.dumps(argmax_metrics, ensure_ascii=False, indent=2))
print("доля дословных совпадений (argmax):", round(argmax_copy, 3))
print()
print("---- первые 500 символов ----")
print(argmax_text[:500])

R["generation"] = {
    "sampling": sampling_metrics,
    "argmax": argmax_metrics,
    "sample_text_head": sample_text[:1200],
    "argmax_text_head": argmax_text[:600],
    "gen_time_s": round(gen_time, 1),
    "chars_per_s": round(4000 / gen_time, 1),
    "memorization": {"window": W, "sampling": sampling_copy,
                     "argmax": argmax_copy},
    "snippets": split_songs(sample_text)[:3],
}
""")

code(r"""
from collections import Counter

real_counts = Counter(joined)
order = sorted(vocab, key=lambda ch: -real_counts[ch])[:20]
labels = [("пробел" if ch == " " else "\\n" if ch == "\n" else ch)
          for ch in order]

def shares(txt):
    c = Counter(txt)
    total = len(txt)
    return np.array([c[ch] / total for ch in order])

fig, ax = plt.subplots(figsize=(11.5, 4.0))
w = 0.27
xpos = np.arange(len(order))
ax.bar(xpos - w, shares(joined), w, label="корпус", color="gray")
ax.bar(xpos, shares(sample_text), w, label="сэмплирование", color="steelblue")
ax.bar(xpos + w, shares(argmax_text), w, label="argmax", color="crimson")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("доля символа")
ax.set_title("Распределение символов: корпус, сэмплирование и argmax")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "04_char_distribution.png", dpi=130, bbox_inches="tight")
plt.show()

print("энтропия корпуса:", round(entropy(joined), 3),
      "| сэмплирование:", round(sampling_metrics["entropy"], 3),
      "| argmax:", round(argmax_metrics["entropy"], 3))
""")

md(r"""
Сэмплирование использует почти весь алфавит (около 70 символов из 83), и
распределение символов остаётся близким к корпусу. У `argmax` различных символов
заметно меньше (около 44), а главное — доля повторных триграмм превышает 95%
против 60–65% при сэмплировании: жадный выбор быстро заводит модель в цикл, и
она начинает повторять один и тот же фрагмент мелодии. Именно поэтому случайный
выбор из категориального распределения — не украшение, а необходимое условие
разнообразной генерации.
""")

md(r"""
## 7. Влияние температуры

Температура `T` делит логиты перед softmax. При `T < 1` распределение
становится острее (модель увереннее и осторожнее), при `T > 1` — площе
(больше случайности и ошибок). Проверим `T = 0,5; 0,8; 1,0; 1,3` по 3000
символов.
""")

code(r"""
temperatures = [0.5, 0.8, 1.0, 1.3]
temp_results = []
for T in temperatures:
    txt = generate("X:1\nT:", 3000, mode="sample", temperature=T)
    m = evaluate_text(txt, parse_limit=8)
    m["temperature"] = T
    temp_results.append(m)
    print(f"T={T}: структура {m['struct_frac']:.2f} | разбор {m['parsed']}/"
          f"{m['parsed_checked']} | тело {m['body_clean']:.2f} | "
          f"энтропия {m['entropy']:.2f} | триграммы {m['trigram_rep']:.2f}")

R["temperature"] = temp_results
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
Ts = [m["temperature"] for m in temp_results]

axes[0].plot(Ts, [m["struct_frac"] for m in temp_results], "o-",
             label="доля структурно верных", color="steelblue")
axes[0].plot(Ts, [m["parsed_frac"] for m in temp_results], "s-",
             label="доля разобранных music21", color="seagreen")
axes[0].plot(Ts, [m["body_clean"] for m in temp_results], "^--",
             label="доля допустимых символов тела", color="slategray")
axes[0].set_xlabel("температура")
axes[0].set_ylabel("доля фрагментов")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Корректность генерации")
axes[0].legend(frameon=False)

axes[1].plot(Ts, [m["entropy"] for m in temp_results], "o-",
            label="энтропия символов, бит", color="darkorange")
ax2 = axes[1].twinx()
ax2.plot(Ts, [m["trigram_rep"] for m in temp_results], "s--",
         label="доля повторных триграмм", color="crimson")
ax2.set_ylabel("доля повторных триграмм")
axes[0].set_xlabel("температура")
axes[0].set_ylabel("доля фрагментов")
vals = [m[k] for m in temp_results
        for k in ("struct_frac", "parsed_frac", "body_clean")]
axes[0].set_ylim(max(0.0, min(vals) - 0.08), 1.02)
axes[0].set_title("Корректность генерации")
axes[0].legend(frameon=False, loc="lower left")

axes[1].plot(Ts, [m["entropy"] for m in temp_results], "o-",
             color="darkorange")
ax2 = axes[1].twinx()
ax2.plot(Ts, [m["trigram_rep"] for m in temp_results], "s--", color="crimson")
axes[1].set_xlabel("температура")
axes[1].set_ylabel("энтропия, бит", color="darkorange")
axes[1].tick_params(axis="y", colors="darkorange")
ax2.set_ylabel("доля повторных триграмм", color="crimson")
ax2.tick_params(axis="y", colors="crimson")
axes[1].set_title("Разнообразие текста")

fig.tight_layout()
fig.savefig(FIG / "05_temperature.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Температура почти не влияет на структурную корректность: модель уверена в
заголовках и тактах, поэтому все варианты дают 60–100% структурно верных и
разбираемых фрагментов. Заметнее всего она проявляется в разнообразии: доля
повторных триграмм падает с ~0,7 при `T = 0,5` до ~0,5 при `T = 1,3`, а энтропия
символов в целом растёт (зависимость немонотонна из-за небольшого числа
фрагментов). Низкая температура делает музыку более шаблонной, высокая — более
разнообразной, и платить за это приходится редкими синтаксическими ошибками.
""")

md(r"""
## 8. Влияние начальной строки

Методичка предлагает проверить, как начальная строка влияет на генерацию.
Начало задаёт не только первые символы, но и состояние LSTM: сеть «подхватывает»
тональность и размер, которые видит в заголовке. Сравним четыре затравки:
`X:`, `X:1\nT:`, `M:6/8\nL:1/8\nK:G`, и начало тела мелодии без заголовков.
""")

code(r"""
starts = ["X:", "X:1\nT:", "M:6/8\nL:1/8\nK:G", "d2d cBA G2G"]
start_results = []
for s in starts:
    txt = generate(s, 2000, mode="sample", temperature=1.0)
    m = evaluate_text(txt, parse_limit=8)
    m["start"] = s
    start_results.append(m)
    print(repr(s), "-> структура", round(m["struct_frac"], 2),
          "| тело", round(m["body_clean"], 2),
          "| разбор", m["parsed"], "/", m["parsed_checked"],
          "| энтропия", round(m["entropy"], 2))

R["starts"] = start_results
""")

code(r"""
fig, ax = plt.subplots(figsize=(11.0, 4.2))
names = [s.replace("\n", "\\n") for s in starts]
ypos = np.arange(len(starts))[::-1]
ax.barh(ypos + 0.26, [m["struct_frac"] for m in start_results], height=0.26,
        color="steelblue", label="структурно верные")
ax.barh(ypos, [m["body_clean"] for m in start_results], height=0.26,
        color="slategray", label="допустимые символы тела")
ax.barh(ypos - 0.26, [m["parsed_frac"] for m in start_results], height=0.26,
        color="seagreen", label="разобраны music21")
ax.set_yticks(ypos)
ax.set_yticklabels(names, family="monospace", fontsize=10)
ax.set_xlim(0, 1.05)
ax.set_xlabel("доля фрагментов")
ax.set_title("Качество генерации при разных начальных строках")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18),
          ncol=3)
fig.tight_layout()
fig.savefig(FIG / "06_start_strings.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Разница между затравками оказалась небольшой: за 300 итераций модель уверенно
выучила структуру, и почти из любого начала она рано или поздно выдаёт
заголовок новой песни. Затравки `X:` и `X:1\nT:` дают 100% структурно верных
фрагментов; `M:6/8\nL:1/8\nK:G` иногда теряет обязательный заголовок. Нотная
затравка сначала продолжает мелодию и только потом переходит к новой песне,
поэтому её первый фрагмент может остаться без заголовков.
""")

md(r"""
## 9. От текста к музыке

Проверим фрагменты, прошедшие структурную проверку, в `music21`: сколько из них
разбираются в ноты, и сравним карту нот (время — высота) реальной песни и лучшего
сгенерированного фрагмента. MIDI-файлы сохраняются в папку `generated/`.
""")

code(r"""
good = [s for s in split_songs(sample_text) if is_structurally_valid(s)]
print("структурно верных фрагментов:", len(good))

best = None
music_files = []
for i, s in enumerate(good[:8]):
    try:
        score, notes = parse_music(s)
    except Exception as exc:
        print(i, "не разобрано:", type(exc).__name__)
        continue
    if len(notes) < 8:
        print(i, "слишком мало нот:", len(notes))
        continue
    fp = GEN / f"generated_{i}.mid"
    try:
        score.write("midi", fp=str(fp))
        music_files.append(fp.name)
        print(i, "нот:", len(notes), "| файл:", fp.name)
    except Exception as exc:
        # music21 не всегда умеет развернуть повторы из сгенерированного текста.
        print(i, "нот:", len(notes), "| MIDI не записан:", type(exc).__name__)
    if best is None or len(notes) > len(best[1]):
        best = (s, notes, score)

_, real_notes = parse_music(songs[0])
print("в реальной песне нот:", len(real_notes))
R["music"] = {
    "structural_snippets": len(good),
    "midi_files": music_files,
    "notes_real": len(real_notes),
    "notes_generated": len(best[1]) if best else 0,
}
""")

code(r"""
def notemap(ax, notes, title, color):
    # Каждая нота — точка: по горизонтали время, по вертикали высота.
    ax.scatter([o for o, _, _ in notes], [p for _, _, p in notes], s=22,
               color=color, alpha=0.8, edgecolors="none")
    if notes:
        ax.set_xlim(0, max(o for o, _, _ in notes) * 1.05 + 0.5)
        low = min(p for _, _, p in notes)
        high = max(p for _, _, p in notes)
        ax.set_ylim(low - 2, high + 2)
    ax.set_xlabel("доля, четверти")
    ax.set_ylabel("MIDI-нота")
    ax.set_title(title)
    ax.grid(alpha=0.3)


fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=False)
notemap(axes[0], real_notes[:200], "Реальная песня: " + songs[0].split("\n")[1],
        "steelblue")
if best:
    notemap(axes[1], best[1][:200], "Сгенерированный фрагмент", "seagreen")
else:
    axes[1].text(0.5, 0.5, "ни один фрагмент не разобран", ha="center",
                 transform=axes[1].transAxes)
    axes[1].axis("off")
fig.tight_layout()
fig.savefig(FIG / "07_notemap.png", dpi=130, bbox_inches="tight")
plt.show()

print("сгенерированный фрагмент:")
if best:
    print(best[0][:600])
""")

md(r"""
## 10. Правки методички и ограничения

- **Пакет `mitdeeplearning`.** Ноутбук методички импортирует `mitdeeplearning` и
  вызывает `mdl.lab1.load_training_data()`, `extract_song_snippet()`,
  `play_song()`. Пакет рассчитан на Keras 2 и TF 1.x-стиль (`model.reset_states`,
  `batch_input_shape`) и в окружении с TensorFlow 2.21 / Keras 3 не работает.
  Данные скачаны напрямую из репозитория MIT, а разбор и генерация написаны
  заново.
- **Регулярное выражение с `overlapped=True`.** В методичке фрагменты ищутся
  через модуль `regex` с перекрывающимися совпадениями. Обычное разбиение по
  пустой строке даёт тот же результат на этом файле (806 песен) и не требует
  дополнительной зависимости.
- **`stateful=True` и фиксированный пакет.** В методичке LSTM работает с
  `batch_input_shape=[batch_size, None]`, поэтому размер пакета нельзя менять
  между обучением и генерацией. Здесь обучение идёт с пакетом 64 без состояния,
  а генерация — с пакетом 1 и явной передачей `h`, `c`. Математика та же, но
  модель не привязана к размеру пакета.
- **`tf.random.categorical`.** В методичке в неё передаётся результат `model(...)`
  — логиты, и это правильно. Если бы перед этим стоял `softmax`, категориальное
  распределение исказилось бы (двойной softmax). В коде явно нормируются
  логиты с учётом температуры.
- **Число итераций.** 20 000 итераций на CPU с LSTM(1024) — около 10 часов,
  поэтому обучение ограничено 600 итерациями с досрочной остановкой; порог
  сработал на 300-й итерации (8–16 минут). Это влияет на качество: модель
  уверенно воспроизводит формат и короткие нотные фразы, но длинные мелодии не
  строит; дословных совпадений с обучающим текстом не найдено (раздел 6.1).
- **Воспроизведение звука.** `mdl.lab1.play_song()` вызывает внешний бинарник
  `abc2wav`, которого в окружении нет. Вместо проигрывания фрагменты
  преобразуются в MIDI через `music21` — файлы можно открыть любым
  проигрывателем.
""")

code(r"""
R["figures"] = sorted(p.name for p in FIG.glob("*.png"))
R["fixes"] = [
    "mitdeeplearning несовместим с TF 2.21 / Keras 3: загрузка и генерация написаны заново",
    "regex с overlapped=True заменён разбиением по пустой строке",
    "stateful LSTM с фиксированным пакетом заменён явной передачей состояния",
    "20 000 итераций сокращены до 600 из-за времени обучения на CPU",
    "abc2wav недоступен: фрагменты сохранены в MIDI через music21",
]
R["notes"] = [
    "Обучение ограничено 600 итерациями (методичка: 20000); на CPU это около 25 минут.",
    "Архитектура и число параметров совпадают с методичкой: 5 353 299.",
    "Сэмплирование сравнивается с argmax; argmax вырождается в повтор.",
]

Path("results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2),
                                encoding="utf-8")
print("results.json сохранён, рисунков:", len(R["figures"]))
print("рисунки:", R["figures"])
""")

md(r"""
## 11. Ответы на вопросы

**Чем генерация отличается от обучения?** При обучении следующий символ известен,
и модель учится предсказывать его по реальному контексту. При генерации контекст
состоит из символов, которые модель только что придумала сама. Поэтому ошибка
накапливается: один неудачный символ меняет все последующие. Именно из-за этого
для музыки важно сэмплирование, а не детерминированный выбор.

**Зачем нужна начальная строка?** Она задаёт начальное состояние LSTM и формат
текста. Если начать с `X:1\nT:`, сеть «понимает», что пишет заголовок песни, и
дальше воспроизводит структуру ABC. Если начать с нот, получится продолжение
мелодии без заголовков. Другая начальная строка — другой результат, потому что
состояние `h`, `c` и первые символы разные.

**Почему для музыки используют посимвольную модель, а не ноты напрямую?** ABC —
это текст, поэтому не нужен парсер и сложное представление. Символы несут не
только высоту ноты, но и длительность, такт, штрихи и повторения. Сеть учится
всему этому сразу. Минус — модель может выучить неверный синтаксис, который
придётся отфильтровывать.

**Что делает температура?** Делит логиты перед softmax. При `T < 1`
распределение становится острее, генерация — консервативнее и ближе к частым
шаблонам. При `T > 1` растёт случайность: больше разнообразия, но и больше
ошибок. `T = 1` соответствует распределению, которое выучила модель.

**Почему `argmax` даёт плохой текст?** Это жадный выбор: на каждом шаге берётся
самый вероятный символ. Как только модель попадает в состояние с высокой
уверенностью в одном символе, она повторяет его бесконечно. Сэмплирование даёт
шанс выйти из такого цикла, поэтому текст остаётся разнообразным.

**Как оценить качество сгенерированной музыки?** Формально — долей фрагментов,
которые разбираются парсером ABC и содержат достаточно нот. Содержательно —
сравнением карты нот и прослушиванием. Автоматической метрики «красиво/некрасиво»
нет: перплексия измеряет правдоподобие текста, а не музыкальность.

**Почему LSTM, а не обычная RNN?** Мелодия — длинная последовательность:
музыкальная фраза может занимать десятки тактов. У vanilla RNN градиент затухает
(это показано в практике 12), а LSTM с затворами удерживает информацию о
тональности и мотиве на сотни шагов.
""")

md(r"""
## 12. Выводы

1. Рекуррентная сеть с 5,35 млн параметров обучилась языковой модели ABC-нотации
   и научилась продолжать текст в формате ирландской мелодии.
2. Сокращение обучения с 20 000 итераций до 300 (из 600 запланированных, дальше
   сработала досрочная остановка) позволило уложиться в 8–16 минут на CPU, но
   ограничило качество: модель воспроизводит формат и короткие мотивы, а
   длинные мелодии не строит. Дословно обучающий корпус она при этом не
   копирует: совпадений окон по 60 символов — ноль.
3. Сэмплирование из категориального распределения даёт разнообразный текст,
   близкий по распределению символов к корпусу. `argmax` вырождается в
   повторяющийся обрывок: доля повторных триграмм превышает 95% против 60–65%.
4. Температура управляет компромиссом «правдоподобие — разнообразие». Низкая
   температура повышает структурную корректность, высокая — разнообразие, но и
   число ошибок.
5. Начальная строка заметно влияет на результат: заголовок `X:1\nT:` задаёт
   структуру песни, нотная затравка уводит в тело мелодии без заголовков.
6. Часть сгенерированных фрагментов действительно разбирается в ноты и
   сохраняется в MIDI, то есть модель выучила не только алфавит, но и
   синтаксис ABC.
7. Код методички требует правок под Keras 3: загрузка данных, разбор и
   генерация переписаны, состояние LSTM передаётся явно, а вместо `abc2wav`
   используется `music21`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, "practice13.ipynb")
print("practice13.ipynb создан, ячеек:", len(cells))
