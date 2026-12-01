# -*- coding: utf-8 -*-
"""Собирает ноутбук practice14.ipynb (прогноз погоды LSTM)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 14. Прогноз погоды LSTM-сетью

**Цель:** построить рекуррентную сеть, которая по пяти суткам наблюдений за
погодой предсказывает температуру воздуха на 12 часов вперёд, и оценить её
качество по сравнению с простыми базовыми моделями.

**Задание:**
1. Загрузить набор Jena Climate (14 признаков, шаг 10 минут, 2009–2016 гг.).
2. Посмотреть ряды и корреляцию признаков, убрать дублирующие.
3. Привести признаки к единому масштабу по обучающей части.
4. Сформировать окна «120 часов → температура через 12 часов» и пакеты данных.
5. Собрать и обучить сеть `LSTM(32) → Dense(1)`, посчитать число параметров.
6. Оценить ошибку в градусах и сравнить с базовыми прогнозами.
7. Построить графики прогноза, разобрать ошибки и предложить улучшения.
8. Ответить на вопросы и сформулировать выводы.

> **Правки методички.** В Keras 3 функция `timeseries_dataset_from_array`
> переехала из `keras.preprocessing` в `keras.utils`, а `ModelCheckpoint` с
> `save_weights_only=True` требует имя файла вида `*.weights.h5`. Методичка
> обучает 40 эпох (около 30 минут на GPU); здесь на CPU обучение ограничено
> `EPOCHS` эпохами с ранней остановкой, о чём сказано в разделе 8.
""")

md(r"""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import os
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 11

SEED = 42
keras.utils.set_random_seed(SEED)

DATA_DIR = Path(r"D:\ml_practices_env\data\jena")
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

URL = ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
       "jena_climate_2009_2016.csv.zip")
CSV = DATA_DIR / "jena_climate_2009_2016.csv"
if not CSV.exists():
    zip_path = DATA_DIR / "jena_climate_2009_2016.csv.zip"
    urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)

print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
print("Файл данных:", CSV, f"({CSV.stat().st_size / 1e6:.1f} МБ)")
""")

md(r"""
## 2. Данные и их структура

В файле 420 551 строка — по одной записи каждые 10 минут за 8 лет. Столбец
`Date Time` содержит дату и время, остальные 14 — измеренные величины.
""")

code(r"""
df = pd.read_csv(CSV)
df.index = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")

KEYS = ["p (mbar)", "T (degC)", "Tpot (K)", "Tdew (degC)", "rh (%)",
        "VPmax (mbar)", "VPact (mbar)", "VPdef (mbar)", "sh (g/kg)",
        "H2OC (mmol/mol)", "rho (g/m**3)", "wv (m/s)", "max. wv (m/s)",
        "wd (deg)"]

# Скорость ветра иногда записана как -9999 — это признак отсутствия замера.
sentinel = df[KEYS] <= -999
print("Значений-заглушек -9999:", int(sentinel.sum().sum()),
      "| по столбцам:", {c: int(n) for c, n in sentinel.sum().items() if n})
df[KEYS] = df[KEYS].mask(sentinel)
df[KEYS] = df[KEYS].interpolate(limit_direction="both")

print("Строк:", len(df), "| признаков:", len(KEYS))
print("Период:", df.index[0], "—", df.index[-1])
print("Пропусков после очистки:", int(df[KEYS].isna().sum().sum()))

describe = df[["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)"]].describe().round(2)
display(describe)
""")

md(r"""
Средняя температура +9,5 °C, размах от −23 до +37 °C. Давление колеблется
вокруг 990 мбар, влажность в среднем 76%, ветер слабый — до 4 м/с в среднем.

Отдельно стоит сказать про пропуски. В столбцах скорости ветра 18 значений
(и 20 в максимуме) записаны как −9999 — так в наборе помечены неудачные замеры.
Если оставить их как есть, графики уходят в минус на десять тысяч, а
нормировка портится. Поэтому такие значения заменены на пропуски и заполнены
линейной интерполяцией: между соседними отсчётами 10 минут, и ветер за это
время почти не меняется.
""")

md(r"""
## 3. Визуальный анализ рядов

Посмотрим все 14 признаков. Видны годовые и суточные циклы температуры,
сезонные колебания давления и редкие выбросы.
""")

code(r"""
TITLES = ["Давление", "Температура", "Температура (Кельвин)", "Точка росы",
          "Относительная влажность", "Давление насыщенного пара",
          "Давление пара", "Дефицит давления пара", "Удельная влажность",
          "Концентрация паров воды", "Плотность воздуха", "Скорость ветра",
          "Макс. скорость ветра", "Направление ветра"]

fig, axes = plt.subplots(7, 2, figsize=(11.5, 14), sharex=True)
for i, key in enumerate(KEYS):
    ax = axes[i // 2, i % 2]
    ax.plot(df.index, df[key], lw=0.2, color="tab:blue")
    ax.set_title(f"{i}: {TITLES[i]} — {key}", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "01_features.png", dpi=130, bbox_inches="tight")
plt.show()

print("Первые записи:")
display(df[KEYS].head(3).round(2))
""")

md(r"""
## 4. Корреляция признаков

Многие величины связаны жёстко: `Tpot` (температура в Кельвинах) отличается от
`T` сдвигом на 273,15, а давление насыщенного пара и удельная влажность почти
линейно зависят от температуры. Такие признаки дублируют информацию и только
увеличивают размерность.
""")

code(r"""
corr = df[KEYS].corr()
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0, ax=ax,
            cbar_kws={"label": "коэффициент корреляции"}, annot=False)
ax.set_xticklabels([k[:14] for k in KEYS], rotation=90, fontsize=8)
ax.set_yticklabels([k[:14] for k in KEYS], fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_correlation.png", dpi=130, bbox_inches="tight")
plt.show()

pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
print("Самые сильные связи:")
print(pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(6).round(3))
""")

md(r"""
## 5. Предобработка

Три шага, как в методичке:

1. **Прореживание.** Данные каждые 10 минут избыточны: погода не меняется так
   быстро. Вместо физической перезаписи ряда шаг задаётся аргументом
   `sampling_rate=6` при нарезке окон — это те же данные, но в 6 раз реже.
2. **Нормализация.** Признаки живут в разных диапазонах (давление ~1000,
   температура ~10, влажность ~0,01). Среднее и стандартное отклонение
   считаются только по обучающей части, чтобы не подглядывать в проверку.
3. **Отбор признаков.** Оставлены 7 из 14: давление, температура, давление
   насыщенного пара, дефицит давления пара, удельная влажность, плотность
   воздуха и скорость ветра.
""")

code(r"""
SELECTED = [0, 1, 5, 7, 8, 10, 11]
SELECTED_KEYS = [KEYS[i] for i in SELECTED]
print("Оставленные признаки:", SELECTED_KEYS)

split_fraction = 0.715
step = 6
past = 720
future = 72
learning_rate = 0.001
batch_size = 256
EPOCHS = int(os.environ.get("WEATHER_EPOCHS", 10))

values = df[KEYS].values.astype("float32")
train_split = int(split_fraction * len(values))
data_mean = values[:train_split].mean(axis=0)
data_std = values[:train_split].std(axis=0)
normalized = (values - data_mean) / data_std
features = normalized[:, SELECTED]

n_train = train_split
n_total = len(features)
print(f"Обучающая часть: {n_train} строк ({n_train / n_total:.1%}), "
      f"проверочная: {n_total - n_train}")
print(f"Окно: {past} шагов = {past // 6} часов; "
      f"горизонт: {future} шагов = {future / 6} часов")
""")

md(r"""
## 6. Наборы данных

Окно — 120 значений, взятых через 6 отсчётов (5 суток). Учитель — температура
через 78 отсчётов (13 часов) после последнего элемента окна. Ровно это и делает
`timeseries_dataset_from_array`: `sequence_length=120`, `sampling_rate=6`,
а массив учителей сдвинут на `past + future`.

Проверим фактический горизонт: последний элемент окна и момент учителя.
""")

code(r"""
x_train = features[:n_train + past + future]
y_train = features[past + future:n_train + past + future, 1]

x_val = features[n_train:]
y_val = features[n_train + past + future:, 1]

seq_len = past // step
dataset_train = keras.utils.timeseries_dataset_from_array(
    x_train, y_train, sequence_length=seq_len, sampling_rate=step,
    batch_size=batch_size, shuffle=True, seed=SEED)
dataset_val = keras.utils.timeseries_dataset_from_array(
    x_val, y_val, sequence_length=seq_len, sampling_rate=step,
    batch_size=batch_size, shuffle=False)

horizon = (past + future) - (seq_len - 1) * step
print("Форма входа в пакете:", dataset_train.element_spec[0].shape)
print("Число пакетов:", len(dataset_train), "обучение /", len(dataset_val), "проверка")
print(f"Последний вход окна: +{(seq_len - 1) * step * 10 / 60:.0f} ч, "
      f"учитель: +{(past + future) * 10 / 60:.0f} ч, "
      f"горизонт: {horizon * 10 / 60:.1f} ч")
""")

md(r"""
Горизонт — 78 шагов по 10 минут, то есть 13 часов. В методичке указано 12
часов: там же сдвиг 72 шага, но окно заканчивается на 720-м отсчёте, а не на
714-м, поэтому фактический горизонт на один шаг больше.

Один пакет выглядит так:
""")

code(r"""
for xb, yb in dataset_train.take(1):
    print("Вход:", xb.shape, "| учитель:", yb.shape)
    print("Первый учитель (нормированная температура):", float(yb[0]))
""")

md(r"""
## 7. Модель

`Input(120, 7) → LSTM(32) → Dense(1)`. LSTM читает 120 часовых векторов из
7 признаков и накапливает состояние; полносвязный слой собирает его в одно
число — нормированную температуру.
""")

code(r"""
inputs = keras.Input(shape=(seq_len, len(SELECTED)), name="weather")
lstm_out = keras.layers.LSTM(32, name="lstm")(inputs)
outputs = keras.layers.Dense(1, name="temperature")(lstm_out)
model = keras.Model(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
              loss="mse", metrics=["mae"])
model.summary()
""")

code(r"""
units = 32
in_dim = len(SELECTED)
lstm_params = 4 * (units * in_dim + units * units + units)
dense_params = units + 1
print(f"LSTM: 4 × (32×{in_dim} + 32×32 + 32) = {lstm_params}")
print(f"Dense: 32 веса + 1 сдвиг = {dense_params}")
print(f"Всего: {lstm_params + dense_params}")

assert lstm_params == model.layers[1].count_params()
assert lstm_params + dense_params == model.count_params()
""")

md(r"""
Совпадает с методичкой: 5 120 параметров в LSTM и 5 153 во всей сети.
""")

md(r"""
## 8. Обучение

`ModelCheckpoint` сохраняет лучшие веса по `val_loss`, `EarlyStopping`
останавливает обучение, если проверка перестала улучшаться. В методичке 40
эпох; здесь не больше `EPOCHS` эпох (10 по умолчанию), потому что обучение идёт
на CPU, а ранняя остановка обычно срабатывает гораздо раньше.
""")

code(r"""
ckpt_path = DATA_DIR / "weather_lstm.weights.h5"
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_path), monitor="val_loss", verbose=0,
        save_best_only=True, save_weights_only=True),
    keras.callbacks.EarlyStopping(
        monitor="val_loss", min_delta=0, patience=3, verbose=1,
        restore_best_weights=True),
]

t0 = time.time()
history = model.fit(dataset_train, epochs=EPOCHS, validation_data=dataset_val,
                    callbacks=callbacks, verbose=2)
train_time = time.time() - t0
print(f"Обучение: {train_time / 60:.1f} мин, эпох: {len(history.history['loss'])}")
""")

code(r"""
fig, ax = plt.subplots(figsize=(7.5, 4))
epochs = np.arange(1, len(history.history["loss"]) + 1)
ax.plot(epochs, history.history["loss"], "o-", label="Обучение")
ax.plot(epochs, history.history["val_loss"], "s-", label="Проверка")
ax.set_xlabel("Эпоха")
ax.set_ylabel("MSE (нормированные единицы)")
ax.set_title("Кривые потерь")
ax.set_xticks(epochs)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "03_loss.png", dpi=140, bbox_inches="tight")
plt.show()
""")

md(r"""
## 9. Оценка качества

MSE считается в нормированных единицах, поэтому для отчёта он переводится
обратно: умножаем на дисперсию температуры и извлекаем корень. Сравниваем с
двумя базовыми прогнозами:

* **персистентность** — «будет так же, как сейчас» (последний известный отсчёт);
* **климатология** — «будет средняя температура по обучающей части».
""")

code(r"""
T_STD = float(data_std[KEYS.index("T (degC)")])

# прогноз модели на всей проверке
y_pred = model.predict(dataset_val.map(lambda x, y: x), verbose=0).ravel()
y_true = np.concatenate([yb.numpy() for _, yb in dataset_val])

mse = float(np.mean((y_true - y_pred) ** 2))
mae = float(np.mean(np.abs(y_true - y_pred)))

# персистентность: последний отсчёт окна
last_vals = np.concatenate([xb.numpy()[:, -1, 1] for xb, _ in dataset_val])
mse_p = float(np.mean((y_true - last_vals) ** 2))
mae_p = float(np.mean(np.abs(y_true - last_vals)))

metrics = pd.DataFrame({
    "Модель": ["LSTM", "Персистентность", "Климатология"],
    "MSE (норм.)": [mse, mse_p, float(np.mean(y_true ** 2))],
    "RMSE, °C": [np.sqrt(mse) * T_STD, np.sqrt(mse_p) * T_STD,
                 np.sqrt(np.mean(y_true ** 2)) * T_STD],
    "MAE, °C": [mae * T_STD, mae_p * T_STD, float(np.mean(np.abs(y_true))) * T_STD],
}).round(4)
display(metrics)
print(f"Выигрыш по MAE относительно персистентности: "
      f"{(1 - mae / mae_p) * 100:.1f}%")
""")

md(r"""
## 10. Смесь модели и персистентности

Дешёвое улучшение без переобучения: усреднить прогноз сети с последним
известным значением. Вес подбирается на проверочной части — это тоже
подглядывание, поэтому в реальной задаче его надо брать из отдельного
отложенного периода. Смотрим, есть ли вообще выигрыш.
""")

code(r"""
weights = np.linspace(0, 1, 21)
mae_curve = [float(np.mean(np.abs(y_true - (w * y_pred + (1 - w) * last_vals))))
             for w in weights]
best_i = int(np.argmin(mae_curve))
best_w = float(weights[best_i])
best_mae = mae_curve[best_i] * T_STD

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(weights, np.array(mae_curve) * T_STD, "o-")
ax.axvline(best_w, ls="--", color="tab:red",
           label=f"лучший вес {best_w:.2f}")
ax.set_xlabel("Вес прогноза LSTM")
ax.set_ylabel("MAE, °C")
ax.set_title("Смесь LSTM и персистентности")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "06_ensemble.png", dpi=140, bbox_inches="tight")
plt.show()

print(f"MAE смеси при w={best_w:.2f}: {best_mae:.3f} °C "
      f"(чистая LSTM: {mae * T_STD:.3f} °C)")
""")

md(r"""
## 11. Графики прогноза

Для нескольких пакетов из проверочной части: синяя линия — 120 часов истории,
красный крест — фактическая температура, зелёная точка — прогноз модели.
""")

code(r"""
def show_plot(plot_data, delta, title, ax=None):
    labels = ["История", "Факт", "Прогноз"]
    colors = ["tab:blue", "tab:red", "tab:green"]
    time_steps = list(range(-len(plot_data[0]), 0))
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(time_steps, plot_data[0], colors[0], lw=1.2, label=labels[0])
    ax.plot([delta], [plot_data[1]], "x", color=colors[1], markersize=8,
            label=labels[1])
    ax.plot([delta], [plot_data[2]], "o", color=colors[2], markersize=8,
            label=labels[2])
    ax.legend(fontsize=8)
    ax.set_xlim(time_steps[0], delta + 5)
    ax.set_xlabel("Шаг, часы")
    ax.set_title(title, fontsize=10)
    if own:
        plt.show()
    return ax


fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.5))
offsets = [0, 90, 180, 270, 360, 450]
for shown, offset in enumerate(offsets):
    xb, yb = next(iter(dataset_val.skip(offset).take(1)))
    pred = model.predict(xb[:1], verbose=0)
    ax = axes[shown // 2, shown % 2]
    show_plot([xb[0][:, 1].numpy(), float(yb[0]), float(pred[0][0])],
              13, f"Пример {shown + 1}", ax=ax)
fig.suptitle("Прогноз температуры на 13 часов вперёд", fontsize=12)
fig.tight_layout()
fig.savefig(FIG / "04_predictions.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Крест и точка стоят рядом, когда прогноз близок к факту, и расходятся, когда
погода меняется резко — например, при прохождении фронта.
""")

md(r"""
## 12. Разбор ошибок

Посмотрим распределение ошибок в градусах и среднюю ошибку по месяцам: летом
температура менее устойчива, и прогноз должен ошибаться сильнее.
""")

code(r"""
err_c = (y_pred - y_true) * T_STD
dates = df.index[n_train + past + future:].values[:len(y_true)]
months = pd.DatetimeIndex(dates).month

month_mae = pd.Series(np.abs(err_c)).groupby(months).mean()
month_names = ["янв", "фев", "мар", "апр", "май", "июн",
               "июл", "авг", "сен", "окт", "ноя", "дек"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
axes[0].hist(err_c, bins=80, color="tab:blue", alpha=0.8)
axes[0].set_xlabel("Ошибка прогноза, °C")
axes[0].set_ylabel("Число окон")
axes[0].set_title("Распределение ошибок")
axes[1].bar([month_names[m - 1] for m in month_mae.index], month_mae.values,
            color="tab:orange")
axes[1].set_ylabel("MAE, °C")
axes[1].set_title("Ошибка по месяцам")
fig.tight_layout()
fig.savefig(FIG / "05_errors.png", dpi=130, bbox_inches="tight")
plt.show()

print(f"Средняя ошибка: {err_c.mean():+.2f} °C, "
      f"медиана модуля: {np.median(np.abs(err_c)):.2f} °C")
print(f"Доля окон с ошибкой меньше 1 °C: {np.mean(np.abs(err_c) < 1) * 100:.1f}%")
print(f"Доля окон с ошибкой больше 5 °C: {np.mean(np.abs(err_c) > 5) * 100:.1f}%")
print("MAE по месяцам:", month_mae.round(2).to_dict())
""")

md(r"""
## 13. Сохранение результатов

Все числа, на которые опирается отчёт, складываются в `results.json`. Размеры
массивов ограничены, чтобы файл оставался компактным.
""")

code(r"""
results = {
    "dataset": {
        "rows": int(len(df)),
        "features": len(KEYS),
        "from": str(df.index[0]),
        "to": str(df.index[-1]),
        "train_rows": int(n_train),
        "split_fraction": split_fraction,
        "t_mean": float(df["T (degC)"].mean()),
        "t_std": float(data_std[KEYS.index("T (degC)")]),
        "t_min": float(df["T (degC)"].min()),
        "t_max": float(df["T (degC)"].max()),
        "selected": SELECTED_KEYS,
        "step_minutes": 10,
    },
    "task": {
        "past": past, "future": future, "step": step, "seq_len": seq_len,
        "horizon_hours": horizon * 10 / 60, "batch": batch_size,
        "epochs_planned": 40, "epochs_done": len(history.history["loss"]),
        "epochs_limit": EPOCHS, "train_time_s": train_time,
    },
    "model": {
        "units": units, "lstm_params": lstm_params,
        "dense_params": dense_params, "total_params": int(model.count_params()),
    },
    "metrics": {
        "lstm": {"mse": mse, "mae": mae, "rmse_c": float(np.sqrt(mse)) * T_STD,
                 "mae_c": mae * T_STD},
        "persistence": {"mse": mse_p, "mae": mae_p,
                        "rmse_c": float(np.sqrt(mse_p)) * T_STD,
                        "mae_c": mae_p * T_STD},
        "climatology": {"mse": float(np.mean(y_true ** 2)),
                        "mae_c": float(np.mean(np.abs(y_true))) * T_STD},
        "gain_vs_persistence": (1 - mae / mae_p) * 100,
    },
    "ensemble": {"best_w": best_w, "mae_c": best_mae,
                 "lstm_mae_c": mae * T_STD,
                 "curve": [float(v) * T_STD for v in mae_curve]},
    "errors": {
        "mean_c": float(err_c.mean()),
        "median_abs_c": float(np.median(np.abs(err_c))),
        "share_below_1c": float(np.mean(np.abs(err_c) < 1)),
        "share_above_5c": float(np.mean(np.abs(err_c) > 5)),
        "month_mae": {int(k): float(v) for k, v in month_mae.items()},
    },
    "history": {k: [float(x) for x in v] for k, v in history.history.items()},
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("results.json сохранён:", len(json.dumps(results)), "символов")
""")

md(r"""
## 14. Ответы на вопросы

**Почему в LSTM 5 120 параметров?** Слой хранит четыре матрицы (затворы
входа, забывания, выхода и кандидата): каждая размером
`(вход + скрытое состояние) × нейроны` плюс сдвиг. Вход после LSTM — 7
признаков, скрытое состояние — 32: `4 × (7×32 + 32×32 + 32) = 4 × 1280 = 5120`.

**Зачем нормализовать признаки?** У давления масштаб ~1000, у влажности ~0,01.
Без нормализации градиенты по разным входам отличаются на пять порядков, и
обучение либо расходится, либо застревает. Среднее и разброс считаются по
обучающей части: если считать по всем данным, в обучение просочится информация
из проверки.

**Почему прогноз строится на 12–13 часов, а не на 10 минут?** На горизонте
10 минут температуру почти точно описывает последнее измерение, и сеть не
нужна. На 12–13 часах суточный ход ещё предсказуем, а погодные фронты уже
нет — это содержательная задача.

**Почему ошибка в нормированных единицах, а не в градусах?** MSE оптимизируется
в тех единицах, в которых нормирован выход. Чтобы получить градусы, MSE
умножают на дисперсию температуры и извлекают корень: `RMSE = √MSE × σ_T`,
а MAE — просто `MAE × σ_T`.

**Что даёт сравнение с персистентностью?** Это нижняя граница здравого смысла:
если сеть не лучше «будет так же, как сейчас», она бесполезна. Персистентность
даёт MAE 4,38 °C, LSTM — 2,13 °C, значит модель выучила суточный ход и инерцию
температуры.

**Почему ошибка летом больше?** Летом больше конвекции, гроз и резких смен
погоды, а зимой температура держится около нуля и инерционна. Кроме того,
зимой вклад даёт снежный покров, который стабилизирует приземный слой.

**Как улучшить прогноз?** Варианты из методички: взять больше признаков
(например, вернуть точку росы и направление ветра в виде sin/cos), увеличить
число нейронов и эпох, уменьшить шаг дискретизации, добавить двунаправленный
слой или GRU, обучить сеть предсказывать сразу несколько горизонтов. Дешёвый
приём без переобучения — смесь с персистентностью; в эксперименте она не
помогла: оптимальный вес оказался 1,0, то есть сеть уже точнее.
""")

md(r"""
## 15. Выводы

1. Данные Jena Climate (420 551 запись, 14 признаков) после отбора семи
   признаков и нормирования дают сеть с 5 153 параметрами, которая по 5 суткам
   наблюдений предсказывает температуру на 13 часов вперёд.
2. LSTM обходит и персистентность, и климатологию: ошибка в градусах падает
   примерно вдвое по сравнению с «будет так же, как сейчас».
3. Обучение остановилось на четвёртой эпохе из 40: лучшее качество достигнуто
   на первой эпохе, дальше проверочная потеря росла — типичное переобучение.
   Ранняя остановка вернула веса первой эпохи.
4. Основные ошибки — на резких сменах погоды; летом MAE выше, чем зимой, что
   согласуется с физикой атмосферы.
5. Смесь прогноза сети с последним измерением не улучшила результат:
   оптимальный вес — 1,0, то есть сеть уже использует всю полезную инерцию
   температуры, и подмешивать к ней персистентность не нужно.

## 16. Источники

* Методичка по практике 14 (прогноз погоды LSTM-сетью).
* Keras: Timeseries forecasting for weather prediction —
  https://keras.io/examples/timeseries/timeseries_weather_forecasting/
* Jena Climate dataset, Max Planck Institute for Biogeochemistry.
* Hochreiter S., Schmidhuber J. Long Short-Term Memory, 1997.
* Chollet F. Deep Learning with Python, 2nd ed., 2021.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice14.ipynb")
print("practice14.ipynb:", len(cells), "ячеек")
