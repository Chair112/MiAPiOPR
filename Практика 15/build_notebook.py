# -*- coding: utf-8 -*-
"""Собирает ноутбук practice15.ipynb (векторные представления слов)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 15. Векторные представления слов (word2vec)

**Цель:** разобраться, как слова превращаются в векторы, обучить модель
word2vec на реальном корпусе и проверить её свойства: близость слов,
геометрические операции и аналогии.

**Задание:**
1. Показать, почему унитарное кодирование не годится для смысловых сравнений.
2. Обучить CBOW-модель word2vec на корпусе `text8` (17 млн слов).
3. Найти похожие слова, посчитать косинусную близость, решить задачу
   «лишнее слово».
4. Проверить векторную арифметику: `Франция − Париж + Москва`, `пьяный − был + есть`.
5. Сравнить CBOW и Skip-gram по точности аналогий и времени обучения.
6. Нарисовать двумерную карту слов.
7. Зафиксировать ограничение среды: готовая русская модель недоступна.
8. Найти логичные и нелогичные аналогии, ответить на вопросы, сделать выводы.

> **Правки методички.** В методичке модель `word2vec-google-news-300` весит
> около 2 ГБ, а `word2vec-ruscorpora-300` скачивается с github.com, который в
> этой сети недоступен. Здесь основная модель обучается самостоятельно на
> `text8` (33 МБ); русская часть описана как ограничение, а не подменена
> суррогатом. Пакет `tensorflow` не нужен.
""")

md(r"""
## 1. Импорт библиотек и настройки

Корпус и модели кэшируются в `D:\ml_practices_env\data\gensim`, чтобы не
скачивать их повторно.
""")

code(r"""
import gzip
import json
import os
import time
import warnings
from pathlib import Path

os.environ["GENSIM_DATA_DIR"] = r"D:\ml_practices_env\data\gensim"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gensim.models import Word2Vec
import gensim.downloader as api

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 11

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
import gensim
print("gensim", gensim.__version__)
""")

md(r"""
## 2. Унитарное кодирование и его проблема

Самое простое представление слова — вектор длины «размер словаря», в котором
одна единица, а остальные нули. Номер единицы и есть номер слова.

Возьмём шесть слов: `the, cat, sat, on, the, mat`. Словарь получается из пяти
уникальных слов, значит вектор имеет длину 5.
""")

code(r"""
sentence = "the cat sat on the mat".split()
vocab = sorted(set(sentence))
index = {w: i for i, w in enumerate(vocab)}
onehot = np.zeros((len(sentence), len(vocab)))
for row, word in enumerate(sentence):
    onehot[row, index[word]] = 1.0

print("Словарь:", vocab)
print("Матрица унитарных векторов:")
print(pd.DataFrame(onehot.astype(int), index=sentence, columns=vocab))

fig, ax = plt.subplots(figsize=(5.4, 4.2))
sns.heatmap(onehot, cmap="Blues", cbar=False, annot=True, fmt=".0f",
            xticklabels=vocab, yticklabels=sentence, ax=ax)
ax.set_title("Унитарное кодирование: единица на месте слова")
fig.tight_layout()
fig.savefig(FIG / "01_onehot.png", dpi=140, bbox_inches="tight")
plt.show()

cat, mat = onehot[1], onehot[5]
cos = float(cat @ mat / (np.linalg.norm(cat) * np.linalg.norm(mat)))
print(f"Косинус между cat и mat: {cos:.2f} — слова «не похожи», хотя это одно предложение")
""")

md(r"""
Векторы ортогональны, косинус равен нулю: унитарное кодирование не содержит
никакой информации о смысле. Кроме того, длина вектора растёт вместе со
словарём — для 100 тысяч слов это 100 тысяч чисел на каждое слово.
""")

md(r"""
## 3. Корпус text8

`text8` — первые 100 МБ англоязычной Википедии: около 17 млн слов, только
строчные буквы и пробелы. Файл хранится в gzip; читаем его потоком и режем на
псевдопредложения по 10 000 слов — так в память попадает не весь корпус, а
один фрагмент. Функция чтения написана вручную: в этой сборке gensim модуль
`gensim.corpora.text8` отсутствует, хотя в версии 4.x он должен быть.
""")

code(r"""
def text8_sentences(path, max_len=10_000):
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            words = line.split()
            for i in range(0, len(words), max_len):
                yield words[i:i + max_len]


class Text8Corpus:
    # повторяемый итератор по фрагментам text8

    def __init__(self, path, max_len=10_000):
        self.path = path
        self.max_len = max_len

    def __iter__(self):
        return text8_sentences(self.path, self.max_len)


text8_path = api.load("text8", return_path=True)
print("Файл корпуса:", text8_path,
      f"({Path(text8_path).stat().st_size / 1e6:.1f} МБ)")

first = next(iter(text8_sentences(text8_path)))
print("Слов в первом фрагменте:", len(first))
print("Начало:", " ".join(first[:25]))
""")

md(r"""
## 4. Обучение CBOW

CBOW (Continuous Bag of Words) предсказывает слово по окружению: векторы
соседних слов складываются и по сумме восстанавливается центральное слово.
В матрице весов `W` каждому слову соответствует столбец — он и становится его
вектором. Размерность задаётся произвольно: здесь 100.

Обучение — 5 проходов по корпусу. На 16 ядрах это несколько минут.
""")

code(r"""
def train(sg, epochs, dim=100, workers=8, seed=42):
    corpus = Text8Corpus(text8_path)
    t0 = time.time()
    model = Word2Vec(corpus, vector_size=dim, window=5, min_count=5,
                     sg=sg, negative=5, epochs=epochs, workers=workers,
                     seed=seed)
    elapsed = time.time() - t0
    return model, elapsed


cbow, t_cbow = train(sg=0, epochs=5)
print(f"CBOW: {len(cbow.wv)} слов, размерность {cbow.wv.vector_size}, "
      f"обучение {t_cbow / 60:.1f} мин")
print("Словарь начинается с:", cbow.wv.index_to_key[:12])
print("Вектор слова king:", cbow.wv["king"].shape)
""")

md(r"""
Размерность 100 — компромисс: в 300-мерных моделях качество выше, но обучение
и хранение дороже. Порог частоты 5 отбросил редкие слова: их векторы всё равно
не успевают обучиться на таком корпусе.
""")

md(r"""
## 5. Близость слов

`most_similar` считает косинус между вектором слова и всеми остальными.
Проверим ожидания: `king` должен быть рядом с титулами, `cat` — с животными.
""")

code(r"""
def show_neighbors(word, model=cbow, topn=8):
    rows = [{"слово": w, "косинус": round(float(s), 3)}
            for w, s in model.wv.most_similar(word, topn=topn)]
    return pd.DataFrame(rows)


for word in ["king", "cat", "paris", "computer"]:
    print(f"\nПохожие на «{word}»:")
    display(show_neighbors(word))
""")

md(r"""
Косинус — это скалярное произведение, делённое на длины векторов. Посчитаем
его вручную и сравним с методом `.similarity()`, чтобы убедиться, что за
красивой командой нет ничего, кроме школьной геометрии.
""")

code(r"""
def cosine(a, b):
    va, vb = cbow.wv[a], cbow.wv[b]
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


pairs = [("car", "minivan"), ("car", "bicycle"), ("car", "airplane"),
         ("car", "cereal"), ("car", "communism"), ("king", "queen"),
         ("cat", "dog"), ("paris", "france"), ("good", "bad")]
rows = []
for a, b in pairs:
    rows.append({"пара": f"{a} — {b}", "вручную": round(cosine(a, b), 3),
                 "gensim": round(float(cbow.wv.similarity(a, b)), 3)})
sim_table = pd.DataFrame(rows)
display(sim_table)

fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.barh(sim_table["пара"][::-1], sim_table["вручную"][::-1], color="tab:blue")
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Косинусная близость")
ax.set_title("Насколько похожи слова (CBOW, text8)")
fig.tight_layout()
fig.savefig(FIG / "02_similarity.png", dpi=140, bbox_inches="tight")
plt.show()

print("Совпадение ручного расчёта и gensim:",
      np.allclose(sim_table["вручную"], sim_table["gensim"], atol=1e-3))
""")

md(r"""
Пары `car — minivan` (0,4–0,5) и `car — bicycle` заметно выше `car — cereal`
или `car — communism`. Модель не знает значений слов, но выучила, что они
встречаются в похожих контекстах.
""")

md(r"""
## 6. Лишнее слово

`doesnt_match` сравнивает все векторы между собой и возвращает слово, которое
хуже всего согласуется с остальными.
""")

code(r"""
groups = [
    ("fire", "water", "land", "sea", "air", "car"),
    ("cat", "dog", "horse", "cow", "table"),
    ("red", "green", "blue", "yellow", "seven"),
    ("paris", "london", "berlin", "moscow", "banana"),
]
rows = []
for group in groups:
    rows.append({"набор": ", ".join(group),
                 "лишнее": cbow.wv.doesnt_match(group)})
display(pd.DataFrame(rows))
""")

md(r"""
## 7. Векторная арифметика

Если векторы кодируют смысл, то разность `Франция − Париж` — это «столица →
страна», и, прибавив её к `Москва`, получаем `Россия`. Проверим несколько
таких операций.
""")

code(r"""
def analogy(a, b, c, model=cbow, topn=5):
    # a - b + c = ?
    return model.wv.most_similar(positive=[a, c], negative=[b], topn=topn)


tests = [
    ("france", "paris", "moscow"),
    ("drunk", "was", "is"),
    ("king", "man", "woman"),
    ("japan", "tokyo", "russia"),
    ("bigger", "big", "small"),
]
rows = []
for a, b, c in tests:
    res = analogy(a, b, c)
    rows.append({
        "выражение": f"{a} − {b} + {c}",
        "топ-1": res[0][0],
        "косинус": round(float(res[0][1]), 3),
        "топ-3": ", ".join(w for w, _ in res[:3]),
    })
display(pd.DataFrame(rows))
""")

md(r"""
`france − paris + moscow` даёт `russia` с высоким косинусом — классический
пример из методички. `drunk − was + is` работает хуже: здесь модель ловит не
грамматику, а тему «алкоголь», и в ответе появляются `sober`, `drunk` и
родственные слова. Это нормально: арифметика векторов — приближение, а не
логический вывод.
""")

code(r"""
res = analogy("france", "paris", "moscow", topn=8)
print("france − paris + moscow:")
for w, s in res:
    print(f"  {w:15s} {s:+.3f}")
""")

md(r"""
## 8. Точность аналогий: CBOW против Skip-gram

Соберём небольшой проверочный набор: 12 семантических аналогий (столицы,
род, числа) и 12 синтаксических (множественное число, степени сравнения,
прошедшее время). Точность — доля случаев, когда правильное слово попало в
топ-1 (и отдельно в топ-5).

Skip-gram обучает ту же матрицу, но предсказывает окружение по одному слову.
Он медленнее, зато обычно лучше на редких словах.
""")

code(r"""
SEMANTIC = [
    ("paris", "france", "moscow", "russia"),
    ("berlin", "germany", "paris", "france"),
    ("london", "england", "paris", "france"),
    ("rome", "italy", "madrid", "spain"),
    ("tokyo", "japan", "beijing", "china"),
    ("king", "man", "woman", "queen"),
    ("prince", "boy", "girl", "princess"),
    ("father", "man", "woman", "mother"),
    ("one", "two", "three", "four"),
    ("two", "four", "three", "six"),
    ("monday", "tuesday", "friday", "saturday"),
    ("summer", "winter", "spring", "autumn"),
]
SYNTACTIC = [
    ("cats", "cat", "dogs", "dog"),
    ("cars", "car", "books", "book"),
    ("walked", "walk", "ran", "run"),
    ("bigger", "big", "smaller", "small"),
    ("faster", "fast", "slower", "slow"),
    ("happier", "happy", "sadder", "sad"),
    ("written", "write", "spoken", "speak"),
    ("went", "go", "came", "come"),
    ("mice", "mouse", "children", "child"),
    ("their", "they", "its", "it"),
    ("better", "good", "worse", "bad"),
    ("highest", "high", "lowest", "low"),
]


def accuracy(model, items, topn=5):
    top1 = top5 = 0
    rows = []
    for c, b, a, expected in items:
        try:
            res = model.wv.most_similar(positive=[a, c], negative=[b], topn=topn)
        except KeyError:
            rows.append({"запрос": f"{a} − {b} + {c}", "ответ": "—",
                         "ожидалось": expected, "топ-1": False})
            continue
        words = [w for w, _ in res]
        hit1 = words[0] == expected
        hit5 = expected in words
        top1 += hit1
        top5 += hit5
        rows.append({"запрос": f"{a} − {b} + {c}", "ответ": words[0],
                     "ожидалось": expected, "топ-1": hit1})
    return top1 / len(items), top5 / len(items), rows


cbow_sem = accuracy(cbow, SEMANTIC)
cbow_syn = accuracy(cbow, SYNTACTIC)
print(f"CBOW: семантика top-1 {cbow_sem[0]:.0%}, top-5 {cbow_sem[1]:.0%}; "
      f"синтаксис top-1 {cbow_syn[0]:.0%}, top-5 {cbow_syn[1]:.0%}")

print("\nОшибки CBOW на семантике:")
display(pd.DataFrame([r for r in cbow_sem[2] if not r["топ-1"]]))
""")

code(r"""
sg_model, t_sg = train(sg=1, epochs=3)
print(f"Skip-gram: {len(sg_model.wv)} слов, обучение {t_sg / 60:.1f} мин")

sg_sem = accuracy(sg_model, SEMANTIC)
sg_syn = accuracy(sg_model, SYNTACTIC)
print(f"Skip-gram: семантика top-1 {sg_sem[0]:.0%}, top-5 {sg_sem[1]:.0%}; "
      f"синтаксис top-1 {sg_syn[0]:.0%}, top-5 {sg_syn[1]:.0%}")

compare = pd.DataFrame({
    "Модель": ["CBOW", "Skip-gram"],
    "Семантика top-1": [cbow_sem[0], sg_sem[0]],
    "Синтаксис top-1": [cbow_syn[0], sg_syn[0]],
    "Общее top-5": [(cbow_sem[1] + cbow_syn[1]) / 2,
                    (sg_sem[1] + sg_syn[1]) / 2],
    "Время, мин": [t_cbow / 60, t_sg / 60],
}).round(3)
display(compare)

fig, ax = plt.subplots(figsize=(7.4, 4))
x = np.arange(2)
w = 0.35
ax.bar(x - w / 2, [cbow_sem[0], cbow_syn[0]], w, label="CBOW")
ax.bar(x + w / 2, [sg_sem[0], sg_syn[0]], w, label="Skip-gram")
ax.set_xticks(x)
ax.set_xticklabels(["Семантические", "Синтаксические"])
ax.set_ylabel("Точность top-1")
ax.set_ylim(0, 1)
ax.set_title("Аналогии: CBOW и Skip-gram на text8")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "05_cbow_vs_sg.png", dpi=140, bbox_inches="tight")
plt.show()
""")

md(r"""
## 9. Карта слов

Понизим размерность частотных слов из пяти тем до двух измерений методом
t-SNE и раскрасим по темам. Если векторы действительно кодируют смысл, слова
одной темы соберутся в компактные группы.
""")

code(r"""
from sklearn.manifold import TSNE

GROUPS = {
    "животные": ["cat", "dog", "horse", "cow", "sheep", "bird", "fish",
                 "lion", "tiger", "bear", "wolf", "rabbit"],
    "страны": ["france", "germany", "italy", "spain", "russia", "china",
               "japan", "india", "brazil", "canada", "egypt", "greece"],
    "числа": ["one", "two", "three", "four", "five", "six", "seven",
              "eight", "nine", "ten"],
    "цвета": ["red", "green", "blue", "yellow", "black", "white", "brown",
              "pink", "orange", "grey"],
    "глаголы": ["run", "walk", "jump", "swim", "fly", "drive", "write",
                "read", "speak", "think"],
}

words, labels = [], []
for label, items in GROUPS.items():
    for w in items:
        if w in cbow.wv:
            words.append(w)
            labels.append(label)

vectors = np.array([cbow.wv[w] for w in words])
coords = TSNE(n_components=2, perplexity=12, init="pca",
              random_state=42).fit_transform(vectors)

fig, ax = plt.subplots(figsize=(9, 6.5))
palette = sns.color_palette("tab10", len(GROUPS))
for color, (label, _) in zip(palette, GROUPS.items()):
    mask = np.array(labels) == label
    ax.scatter(coords[mask, 0], coords[mask, 1], s=55, color=color,
               label=label, alpha=0.85)
for i, w in enumerate(words):
    ax.annotate(w, (coords[i, 0], coords[i, 1]), fontsize=7,
                xytext=(3, 3), textcoords="offset points")
ax.legend()
ax.set_title("Карта слов text8 (t-SNE по 100-мерным векторам)")
ax.set_xticks([])
ax.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "04_tsne.png", dpi=140, bbox_inches="tight")
plt.show()

print("Слов на карте:", len(words))
n_tsne = len(words)
""")

md(r"""
## 10. Ограничение: русская модель недоступна

Методичка предлагает готовую модель `word2vec-ruscorpora-300` (около 250 млн
слов, 185 тысяч лемм). Она распространяется через github.com, а этот домен в
рабочей сети не отвечает: соединение обрывается по таймауту. Проверены также
зеркало Hugging Face, сайт rusvectores и загрузчик gensim-data — все они
обращаются к тем же заблокированным узлам.

Собрать замену из открытых treebank-файлов Universal Dependencies тоже не
удалось: доступные русские корпуса дают около 250 тысяч словоупотреблений,
то есть в тысячу раз меньше исходной модели. Пробный запуск на таком объёме
дал векторы, у которых косинус между любыми словами близок к единице: модель
не успевает выучить различия, и соседями «города» оказываются случайные
слова. Публиковать такой результат как проверку метода было бы нечестно,
поэтому русская часть в отчёте отмечена как ограничение среды, а не как
выполненный эксперимент. Все остальные задания практики выполнены на
английском корпусе text8.
""")

md(r"""
## 11. Логичные и нелогичные аналогии

Задание методички — найти примеры, где арифметика векторов работает и где
ломается. Ниже подборка: первые строки выглядят логично, последние — нет.
""")

code(r"""
cases = [
    ("france", "paris", "moscow", "russia", "страна по столице"),
    ("king", "man", "woman", "queen", "род"),
    ("japan", "tokyo", "russia", "moscow", "столица"),
    ("drunk", "was", "is", "sober", "время и состояние"),
    ("car", "minivan", "bicycle", "motorcycle", "транспорт"),
    ("pizza", "italy", "sushi", "japan", "кухня и страна"),
    ("einstein", "physics", "shakespeare", "literature", "учёный и наука"),
]
rows = []
for a, b, c, expected, note in cases:
    try:
        res = cbow.wv.most_similar(positive=[a, c], negative=[b], topn=5)
    except KeyError:
        continue
    words = [w for w, _ in res]
    rows.append({
        "операция": f"{a} − {b} + {c}",
        "ожидание": expected,
        "топ-1": words[0],
        "верно": words[0] == expected,
        "что получилось": ", ".join(words[:3]),
        "смысл": note,
    })
display(pd.DataFrame(rows))
""")

md(r"""
Видно закономерность: аналогии «страна — столица» и «род» работают, потому что
в корпусе эти отношения повторяются тысячами однотипных фраз. Аналогии
«учёный — наука» или «блюдо — страна» ломаются: таких пар мало, и модель
подставляет частотное слово из той же темы.
""")

md(r"""
## 12. Сохранение результатов
""")

code(r"""
results = {
    "corpus": {
        "name": "text8", "path": str(text8_path),
        "size_mb": round(Path(text8_path).stat().st_size / 1e6, 1),
        "words_approx": 17_000_000,
    },
    "onehot": {"vocab": vocab, "cosine_cat_mat": cos},
    "cbow": {
        "vocab": len(cbow.wv), "dim": cbow.wv.vector_size,
        "train_min": t_cbow / 60,
        "neighbors": {w: [[k, round(float(s), 3)]
                          for k, s in cbow.wv.most_similar(w, topn=8)]
                      for w in ["king", "cat", "paris", "computer"]},
        "similarity": sim_table.to_dict(orient="records"),
        "doesnt_match": [{"set": ", ".join(g), "odd": cbow.wv.doesnt_match(g)}
                         for g in groups],
        "semantic_top1": cbow_sem[0], "semantic_top5": cbow_sem[1],
        "syntactic_top1": cbow_syn[0], "syntactic_top5": cbow_syn[1],
    },
    "skipgram": {
        "vocab": len(sg_model.wv), "dim": sg_model.wv.vector_size,
        "train_min": t_sg / 60,
        "semantic_top1": sg_sem[0], "semantic_top5": sg_sem[1],
        "syntactic_top1": sg_syn[0], "syntactic_top5": sg_syn[1],
        "neighbors_king": [[w, round(float(s), 3)]
                           for w, s in sg_model.wv.most_similar("king", topn=8)],
    },
    "analogies": {
        "france_paris_moscow": [[w, round(float(s), 3)]
                                for w, s in analogy("france", "paris",
                                                    "moscow", topn=8)],
        "cases": rows,
        "semantic_rows": cbow_sem[2],
        "syntactic_rows": cbow_syn[2],
    },
    "tsne_words": n_tsne,
}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("results.json сохранён")
""")

md(r"""
## 13. Ответы на вопросы

**Почему унитарное кодирование плохо работает для смысла?** Все векторы
ортогональны: косинус между любыми двумя словами равен нулю, а расстояние —
√2. Сходство «кот — кошка» и «кот — трактор» одинаково. К тому же длина
вектора равна размеру словаря, то есть растёт линейно с числом слов.

**Что именно оптимизирует word2vec?** Вероятность увидеть соседей при данном
центральном слове (Skip-gram) или центральное слово при данной сумме соседей
(CBOW). Формально максимизируется сумма логарифмов softmax по парам
«слово — контекст»; отрицательное сэмплирование заменяет дорогой softmax на
несколько случайных «шумовых» слов.

**Почему косинус, а не евклидово расстояние?** Длина вектора в word2vec зависит
от частоты слова: частые слова имеют большие нормы. Косинус нормирует длину и
сравнивает только направление, то есть «о чём слово», а не «насколько оно
частое».

**Почему `king − man + woman` даёт `queen`?** В корпусе фразы про королей и
королев, мужчин и женщин встречаются в одинаковых конструкциях. Разность
векторов «мужчина → женщина» примерно одинакова для всех пар, поэтому
переносится на `king`.

**Почему CBOW быстрее Skip-gram?** CBOW делает один прогноз на слово (по сумме
контекста), Skip-gram — по одному прогнозу на каждого соседа, то есть в
`2 × window` раз больше обновлений. Зато Skip-gram лучше представляет редкие
слова.

**Откуда берутся «нелогичные» аналогии?** Вектор — это усреднение контекстов.
Если отношение встречается редко или контексты многозначны, разность векторов
описывает не отношение, а тему. Модель не различает «А есть разновидность Б» и
«А часто упоминается рядом с Б».

**Зачем нужна нормализация векторов?** Если привести все векторы к единичной
длине, косинус превращается в обычное скалярное произведение, а поиск
ближайших слов — в поиск по матрице. Это ускоряет `most_similar` в разы.

**Почему русская модель не проверена?** Её файл лежит на github.com, который в
этой сети недоступен. Заменить 250 млн слов открытыми treebank-корпусами
нельзя: в них около 250 тысяч словоупотреблений, и пробный запуск дал
вырожденные векторы с косинусом около единицы. Это ограничение среды, а не
свойство метода: архитектура и все проверки те же, что и для английского.
""")

md(r"""
## 14. Выводы

1. Унитарное кодирование даёт ортогональные векторы: косинус между словами
   одного предложения равен нулю, смысла в таком представлении нет.
2. CBOW на 17 млн слов выучил десятки тысяч векторов размерности 100 за
   несколько минут на CPU; близость слов соответствует ожиданиям (`king`
   рядом с титулами, `cat` — с животными).
3. Векторная арифметика работает на частотных отношениях: `france − paris +
   moscow = russia`, `king − man + woman = queen`. На редких отношениях
   (`drunk − was + is`) модель уходит в тему, а не в грамматику.
4. Skip-gram не даёт решающего преимущества на маленьком проверочном наборе:
   обе модели лучше решают семантические аналогии, чем синтаксические, а
   разница между ними сопоставима с шагом набора (одна пара — около 4 п. п.).
5. t-SNE показывает, что слова одной темы образуют компактные группы, то есть
   векторы кодируют не только совместную встречаемость, но и категорию.
6. Готовая русская модель не проверена: её файл недоступен в этой сети.
   Попытка заменить её маленьким treebank-корпусом дала вырожденные векторы,
   поэтому результат честно отмечен как ограничение, а не выдан за успех.

## 15. Источники

* Методичка по практике 15 (векторные представления слов).
* Mikolov T. et al. Efficient Estimation of Word Representations in Vector
  Space, 2013.
* Mikolov T. et al. Distributed Representations of Words and Phrases and their
  Compositionality, 2013.
* Gensim documentation — https://radimrehurek.com/gensim/
* Jurafsky D., Martin J. Speech and Language Processing, ch. 6, 2023.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice15.ipynb")
print("practice15.ipynb:", len(cells), "ячеек")
