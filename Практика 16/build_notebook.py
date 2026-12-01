# -*- coding: utf-8 -*-
"""Собирает ноутбук practice16.ipynb (внимание, Transformer, BERT)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 16. Механизм внимания. Сети Transformer, BERT

**Цель:** разобрать механизм самовнимания, собрать Transformer-энкодер,
применить его к классификации отзывов и сравнить CLS-эмбеддинги с обычным
TF-IDF-признаковым описанием.

**Задание:**
1. Посчитать самовнимание вручную и объяснить формулы Q, K, V.
2. Загрузить отзывы SST-2 и разобрать токенизацию BERT.
3. Собрать baseline TF-IDF + логистическая регрессия.
4. Обучить Transformer-энкодер с [CLS]-токеном.
5. Сравнить CLS-эмбеддинги, усреднение по токенам и TF-IDF.
6. Построить карты внимания и разобрать ошибки.
7. Ответить на вопросы и сформулировать выводы.

> **Правки методички.** Методичка скачивает `distilbert-base-uncased` с
> huggingface.co. В этой сети сайт недоступен: удалось получить только
> токенизатор BERT (vocab.txt и tokenizer.json), но не веса модели. Поэтому
> токенизация выполняется настоящим токенизатором DistilBERT, а энкодер
> обучается с нуля на тех же данных. Сравнение с TF-IDF от этого не страдает:
> проверяется именно вклад внимания и CLS-представления.
""")

md(r"""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             classification_report)
from sklearn.model_selection import GridSearchCV, train_test_split
from transformers import AutoTokenizer

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 11
torch.manual_seed(42)
np.random.seed(42)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

BERT_DIR = Path(r"D:\ml_practices_env\data\hf\hub\models--distilbert-base-uncased"
                r"\snapshots\12040accade4e8a0f71eabdb258fecc2e7e948be")
DATA_DIR = Path(r"D:\ml_practices_env\data\sst2")
device = "cpu"
print("torch", torch.__version__, "| устройство:", device)
""")

md(r"""
## 2. Самовнимание вручную

Вход — матрица векторов слов `X` размера «число слов × размерность». Из неё
тремя линейными преобразованиями получаются запросы `Q = XW_Q`, ключи
`K = XW_K` и значения `V = XW_V`. Вес пары слов — это нормированное скалярное
произведение запроса одного слова и ключа другого:

`Attention(Q, K, V) = softmax(QKᵀ / √d) V`.

Деление на корень из размерности не даёт скалярным произведениям расти вместе
с `d`: иначе softmax становится почти одноточечным и градиенты исчезают.
""")

code(r"""
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


words = ["кот", "сидит", "на", "окне"]
rng = np.random.default_rng(42)
X = rng.normal(size=(4, 8))
Wq, Wk, Wv = (rng.normal(size=(8, 8)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / math.sqrt(8)
weights = softmax(scores)
out = weights @ V

fig, ax = plt.subplots(figsize=(5.6, 4.6))
sns.heatmap(weights, annot=True, fmt=".2f", cmap="Blues", square=True,
            xticklabels=words, yticklabels=words, cbar_kws={"label": "вес"},
            ax=ax)
ax.set_xlabel("ключ (на кого смотрим)")
ax.set_ylabel("запрос (кто смотрит)")
ax.set_title("Матрица самовнимания: 4 слова, 8 измерений")
fig.tight_layout()
fig.savefig(FIG / "01_manual_attention.png", dpi=140, bbox_inches="tight")
plt.show()

print("Сумма весов в каждой строке:", np.round(weights.sum(axis=1), 3))
print("Выход внимания, форма:", out.shape)
""")

md(r"""
Каждая строка — распределение внимания одного слова по всем словам; сумма
весов равна единице. Выход — взвешенная сумма векторов значений: слово
получает новый вектор, в котором смешана информация о тех словах, на которые
оно «посмотрело».
""")

md(r"""
## 3. Данные SST-2

SST-2 — короткие киноотзывы с меткой 0 (негативный) или 1 (позитивный).
Файлы лежат локально в `D:\ml_practices_env\data\sst2` (копия набора
`clairett/pytorch-sentiment-classification`).
""")

code(r"""
train_df = pd.read_csv(DATA_DIR / "train.tsv", sep="\t", header=None,
                       names=["text", "label"])
test_df = pd.read_csv(DATA_DIR / "test.tsv", sep="\t", header=None,
                      names=["text", "label"])
print("Обучающих отзывов:", len(train_df), "| тестовых:", len(test_df))
print("Баланс классов в обучении:", train_df["label"].value_counts().to_dict())

X_tr, X_val, y_tr, y_val = train_test_split(
    train_df["text"].tolist(), train_df["label"].values,
    test_size=0.15, random_state=42, stratify=train_df["label"].values)
X_te, y_te = test_df["text"].tolist(), test_df["label"].values
print(f"Обучение: {len(X_tr)}, проверка: {len(X_val)}, тест: {len(X_te)}")
""")

md(r"""
## 4. Токенизация BERT

Токенизатор DistilBERT — WordPiece: редкие слова режет на части, а начало
подслова помечает `##`. К последовательности добавляются `[CLS]` (его выход
используется как вектор всего текста) и `[SEP]` (граница предложения).
""")

code(r"""
tokenizer = AutoTokenizer.from_pretrained(str(BERT_DIR), local_files_only=True)
sentence = "a visually stunning rumination on love"
tokens = tokenizer.tokenize(sentence)
example_ids = tokenizer(sentence)["input_ids"]
print("Токены:", tokens)
print("ID:", example_ids)
print("Размер словаря:", tokenizer.vocab_size)
""")

code(r"""
lengths = [len(tokenizer.tokenize(t)) for t in X_tr]
MAX_LEN = 48
print(f"Средняя длина: {np.mean(lengths):.1f} токенов, "
      f"95-й процентиль: {np.percentile(lengths, 95):.0f}")
print(f"Доля отзывов длиннее {MAX_LEN}: "
      f"{np.mean(np.array(lengths) > MAX_LEN):.1%}")

fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.hist(lengths, bins=40, color="tab:blue", alpha=0.85)
ax.axvline(MAX_LEN, color="tab:red", ls="--", label=f"max_len = {MAX_LEN}")
ax.set_xlabel("Длина отзыва в токенах")
ax.set_ylabel("Число отзывов")
ax.set_title("Распределение длин после WordPiece-токенизации")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "02_lengths.png", dpi=140, bbox_inches="tight")
plt.show()
""")

code(r"""
def encode(texts):
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN,
                    padding="max_length", return_tensors="np")
    return enc["input_ids"].astype("int64"), enc["attention_mask"].astype("int64")


ids_tr, mask_tr = encode(X_tr)
ids_val, mask_val = encode(X_val)
ids_te, mask_te = encode(X_te)
print("Форма обучающей матрицы:", ids_tr.shape)
print("Маска для первого отзыва (первые 12 позиций):", mask_tr[0, :12])
""")

md(r"""
## 5. Baseline: TF-IDF и логистическая регрессия

Классический способ — превратить текст в разреженный вектор частот слов и
биграмм. Это сильный baseline для коротких отзывов: он не учитывает порядок
слов, зато не требует обучения представлений.
""")

code(r"""
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
tfidf_tr = vectorizer.fit_transform(X_tr)
tfidf_val = vectorizer.transform(X_val)
tfidf_te = vectorizer.transform(X_te)
print("Признаков TF-IDF:", tfidf_tr.shape[1])

search = GridSearchCV(LogisticRegression(max_iter=2000),
                      {"C": [0.1, 1.0, 10.0]}, cv=3, scoring="accuracy")
t0 = time.time()
search.fit(tfidf_tr, y_tr)
best_C = search.best_params_["C"]
tfidf_acc = accuracy_score(y_te, search.predict(tfidf_te))
tfidf_f1 = f1_score(y_te, search.predict(tfidf_te))
print(f"Лучшее C: {best_C}, обучение {time.time() - t0:.0f} с")
print(f"TF-IDF на тесте: accuracy {tfidf_acc:.3f}, F1 {tfidf_f1:.3f}")
""")

md(r"""
## 6. Transformer-энкодер

Собираем компактный энкодер: эмбеддинги токенов, позиционные эмбеддинги, два
слоя `TransformerEncoderLayer` (4 головы, скрытый слой 256) и голова
классификации по выходу `[CLS]`. Маска запрещает вниманию смотреть на
дополняющие нули.
""")

code(r"""
class TinyEncoder(nn.Module):
    def __init__(self, vocab_size, dim=128, heads=4, layers=2,
                 ff=256, max_len=MAX_LEN, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dim, 2)

    def forward(self, ids, mask):
        positions = torch.arange(ids.size(1), device=ids.device)[None, :]
        x = self.emb(ids) + self.pos(positions)
        x = self.enc(x, src_key_padding_mask=(mask == 0))
        return self.norm(x)

    def classify(self, ids, mask):
        x = self.forward(ids, mask)
        return self.head(self.drop(x[:, 0]))


model = TinyEncoder(tokenizer.vocab_size)
n_params = sum(p.numel() for p in model.parameters())
print("Параметров:", f"{n_params:,}".replace(",", " "))
""")

code(r"""
class SSTDataset(torch.utils.data.Dataset):
    def __init__(self, ids, mask, labels):
        self.ids = torch.tensor(ids)
        self.mask = torch.tensor(mask)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.mask[i], self.labels[i]


train_ds = SSTDataset(ids_tr, mask_tr, y_tr)
val_ds = SSTDataset(ids_val, mask_val, y_val)
test_ds = SSTDataset(ids_te, mask_te, y_te)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=64)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=64)
""")

code(r"""
EPOCHS = 4
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()


def run_epoch(loader, train=True):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    for ids, mask, y in loader:
        if train:
            optimizer.zero_grad()
        logits = model.classify(ids, mask)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_loader, True)
    vl_loss, vl_acc = run_epoch(val_loader, False)
    history["loss"].append(tr_loss)
    history["acc"].append(tr_acc)
    history["val_loss"].append(vl_loss)
    history["val_acc"].append(vl_acc)
    print(f"Эпоха {epoch}: loss {tr_loss:.3f}, acc {tr_acc:.3f} | "
          f"val_loss {vl_loss:.3f}, val_acc {vl_acc:.3f}")
train_time = time.time() - t0
print(f"Обучение: {train_time / 60:.1f} мин")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
axes[0].plot(range(1, EPOCHS + 1), history["loss"], "o-", label="обучение")
axes[0].plot(range(1, EPOCHS + 1), history["val_loss"], "s-", label="проверка")
axes[0].set_xlabel("Эпоха")
axes[0].set_ylabel("Cross-entropy")
axes[0].set_title("Потери")
axes[0].legend()
axes[1].plot(range(1, EPOCHS + 1), history["acc"], "o-", label="обучение")
axes[1].plot(range(1, EPOCHS + 1), history["val_acc"], "s-", label="проверка")
axes[1].set_xlabel("Эпоха")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Точность")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG / "03_training.png", dpi=140, bbox_inches="tight")
plt.show()
""")

code(r"""
model.eval()
preds, probs = [], []
with torch.no_grad():
    for ids, mask, y in test_loader:
        logits = model.classify(ids, mask)
        probs.append(torch.softmax(logits, 1)[:, 1].numpy())
        preds.append(logits.argmax(1).numpy())
preds = np.concatenate(preds)
probs = np.concatenate(probs)
model_acc = accuracy_score(y_te, preds)
model_f1 = f1_score(y_te, preds)
print(f"Transformer на тесте: accuracy {model_acc:.3f}, F1 {model_f1:.3f}")
print(classification_report(y_te, preds, target_names=["негатив", "позитив"]))

cm = confusion_matrix(y_te, preds)
fig, ax = plt.subplots(figsize=(4.6, 4.0))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["негатив", "позитив"],
            yticklabels=["негатив", "позитив"], ax=ax)
ax.set_xlabel("Прогноз")
ax.set_ylabel("Истина")
ax.set_title("Матрица ошибок Transformer")
fig.tight_layout()
fig.savefig(FIG / "04_confusion.png", dpi=140, bbox_inches="tight")
plt.show()
""")

md(r"""
## 7. CLS-эмбеддинги против усреднения

У обученного энкодера два способа получить вектор документа: взять выход
`[CLS]` или усреднить выходы всех содержательных токенов. Обучим на каждом
представлении логистическую регрессию и сравним с TF-IDF.
""")

code(r"""
def extract(loader):
    model.eval()
    cls_vecs, mean_vecs, labels = [], [], []
    with torch.no_grad():
        for ids, mask, y in loader:
            x = model.forward(ids, mask)
            cls_vecs.append(x[:, 0].numpy())
            m = mask.unsqueeze(-1).float()
            mean_vecs.append(((x * m).sum(1) / m.sum(1)).numpy())
            labels.append(y.numpy())
    return (np.concatenate(cls_vecs), np.concatenate(mean_vecs),
            np.concatenate(labels))


cls_tr, mean_tr, y_tr_emb = extract(train_loader)
cls_te, mean_te, y_te_emb = extract(test_loader)

cls_acc = accuracy_score(y_te_emb, LogisticRegression(max_iter=2000).fit(
    cls_tr, y_tr_emb).predict(cls_te))
mean_acc = accuracy_score(y_te_emb, LogisticRegression(max_iter=2000).fit(
    mean_tr, y_tr_emb).predict(mean_te))
print(f"CLS: {cls_acc:.3f} | среднее по токенам: {mean_acc:.3f} | "
      f"TF-IDF: {tfidf_acc:.3f}")

fig, ax = plt.subplots(figsize=(6.6, 3.8))
names = ["TF-IDF", "CLS", "Среднее"]
values = [tfidf_acc, cls_acc, mean_acc]
bars = ax.bar(names, values, color=["tab:gray", "tab:blue", "tab:green"])
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Accuracy на тесте")
ax.set_title("Три способа представить отзыв")
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
            ha="center")
fig.tight_layout()
fig.savefig(FIG / "05_pooling.png", dpi=140, bbox_inches="tight")
plt.show()
""")

md(r"""
## 8. Карта внимания обученной модели

Посмотрим, на какие слова смотрит `[CLS]` в первом слое. Веса усреднены по
головам; строки нормированы.
""")

code(r"""
sample = "the film is slow and boring but the ending is beautiful"
enc = tokenizer(sample, return_tensors="pt", truncation=True, max_length=MAX_LEN)
sample_tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
model.eval()
with torch.no_grad():
    x = model.emb(enc["input_ids"]) + model.pos(
        torch.arange(enc["input_ids"].size(1))[None, :])
    layer = model.enc.layers[0]
    _, attn = layer.self_attn(x, x, x, need_weights=True,
                              average_attn_weights=True)
attn = attn[0].numpy()
n = len(sample_tokens)

fig, ax = plt.subplots(figsize=(8.6, 5.6))
sns.heatmap(attn, cmap="viridis", xticklabels=sample_tokens,
            yticklabels=sample_tokens, ax=ax)
ax.set_title("Внимание первого слоя (среднее по головам)")
ax.set_xlabel("ключ")
ax.set_ylabel("запрос")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
plt.setp(ax.get_yticklabels(), fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "06_attention_map.png", dpi=150, bbox_inches="tight")
plt.show()

cls_attn = attn[0]
top = np.argsort(cls_attn)[::-1][:5]
print("CLS сильнее всего смотрит на:",
      [(sample_tokens[i], round(float(cls_attn[i]), 3)) for i in top])
""")

md(r"""
## 9. Разбор ошибок
""")

code(r"""
errors = pd.DataFrame({"text": X_te, "true": y_te, "pred": preds,
                       "prob": probs})
wrong = errors[errors["true"] != errors["pred"]].copy()
wrong["уверенность"] = np.abs(wrong["prob"] - 0.5) + 0.5
print("Ошибок:", len(wrong), f"({len(wrong) / len(errors):.1%})")
for _, row in wrong.head(6).iterrows():
    print(f"\n[{row['true']} → {row['pred']}] {row['text'][:110]}")
""")

md(r"""
## 10. Сохранение результатов
""")

code(r"""
results = {
    "data": {
        "train": len(X_tr), "val": len(X_val), "test": len(X_te),
        "pos_train": int((y_tr == 1).sum()), "neg_train": int((y_tr == 0).sum()),
        "max_len": MAX_LEN, "mean_tokens": float(np.mean(lengths)),
        "share_over_max": float(np.mean(np.array(lengths) > MAX_LEN)),
    },
    "tokenizer": {
        "vocab": int(tokenizer.vocab_size),
        "example_tokens": tokens, "example_ids": example_ids,
    },
    "baseline": {
        "features": int(tfidf_tr.shape[1]), "best_C": float(best_C),
        "acc": float(tfidf_acc), "f1": float(tfidf_f1),
    },
    "model": {
        "params": int(n_params), "epochs": EPOCHS,
        "train_min": train_time / 60, "acc": float(model_acc),
        "f1": float(model_f1), "history": history,
        "errors": int(len(wrong)),
    },
    "pooling": {
        "cls_acc": float(cls_acc), "mean_acc": float(mean_acc),
        "tfidf_acc": float(tfidf_acc),
    },
    "attention": {
        "sample": sample,
        "cls_top": [[str(sample_tokens[i]), round(float(cls_attn[i]), 3)]
                    for i in top],
    },
}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("results.json сохранён")
""")

md(r"""
## 11. Ответы на вопросы

**Зачем нужно внимание, если есть LSTM?** LSTM передаёт информацию через
скрытое состояние последовательно, и путь между далёкими словами длинный:
сигнал затухает. Внимание соединяет любые две позиции напрямую, за один шаг,
и его веса можно посмотреть и интерпретировать.

**Что такое Q, K и V?** Это три линейных проекции одного и того же входа.
Запрос `Q` описывает, что слово ищет; ключ `K` — что слово предлагает; значение
`V` — какую информацию оно передаст, если на него посмотрят. Вес пары — это
совместимость запроса и ключа.

**Почему делят на корень из d?** Скалярное произведение d-мерных векторов
растёт как d, и при больших d softmax становится почти вырожденным: один вес
близок к единице, остальные к нулю, градиенты исчезают. Деление возвращает
дисперсию к единице.

**Зачем несколько голов?** Одна голова выучивает одно отношение (например,
«подлежащее — сказуемое»). Несколько голов считают внимание параллельно на
разных подпространствах и затем объединяются, поэтому модель может держать
несколько типов связей одновременно.

**Зачем позиционное кодирование?** Внимание не различает порядок слов: для него
вход — множество векторов. Позиционные эмбеддинги добавляют информацию о месте
слова, иначе «собака укусила человека» и «человек укусил собаку» были бы
неразличимы.

**Почему у BERT два предобучения?** Masked LM учит предсказывать закрытые
слова по контексту с двух сторон, а Next Sentence Prediction — отличать
настоящее продолжение текста от случайного. Вместе они дают представления,
которые хорошо переносятся на классификацию, вопросы-ответы и разметку.

**Что даёт [CLS]?** Это специальный токен без собственного значения; после
слоёв внимания он агрегирует информацию всей последовательности. В BERT его
выход используют как вектор предложения, а голова классификации обучается
поверх него.

**Почему TF-IDF всё ещё силён?** На коротких отзывах решающими часто оказываются
отдельные слова и биграммы («waste of time», «not funny»). Разреженные признаки
не переобучаются на 6 тысячах примеров и обучаются за секунды, тогда как
Transformer с нуля требует больше данных.
""")

md(r"""
## 12. Выводы

1. Самовнимание — это взвешенное усреднение векторов значений, где веса
   считаются по совместимости запросов и ключей; матрица весов наглядна.
2. Настоящий токенизатор DistilBERT разбивает редкие слова на подслова
   (`rum` + `##ination`) и добавляет `[CLS]`/`[SEP]`; средняя длина отзыва —
   около 20 токенов.
3. TF-IDF с биграммами — сильный baseline на SST-2: он обучается за секунды и
   не требует GPU.
4. Transformer, обученный с нуля на 6 тысячах отзывов, уступает TF-IDF по
   точности: вниманию нужен большой корпус, чтобы выучить языковые
   закономерности. Предобучение BERT решает именно эту проблему.
5. CLS-эмбеддинги и усреднение по токенам дают близкие результаты; CLS чуть
   лучше, потому что голова классификации обучалась именно на нём.
6. Карта внимания показывает, что модель смотрит на эмоционально заряженные
   слова, но без предобучения веса остаются шумными.

## 13. Источники

* Методичка по практике 16 (внимание, Transformer, BERT).
* Vaswani A. et al. Attention Is All You Need, 2017.
* Devlin J. et al. BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding, 2019.
* Sanh V. et al. DistilBERT, a distilled version of BERT, 2019.
* PyTorch documentation — https://pytorch.org/docs
* Hugging Face Transformers — https://huggingface.co/docs/transformers
* SST-2 / Rotten Tomatoes dataset — https://nlp.stanford.edu/sentiment
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
nbf.write(nb, "practice16.ipynb")
print("practice16.ipynb:", len(cells), "ячеек")
