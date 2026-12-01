# -*- coding: utf-8 -*-
"""Формирует отчёт по практике 1 в формате DOCX на основе results.json и figures."""
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import sklearn
import seaborn

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
data = json.loads((BASE / "results.json").read_text(encoding="utf-8"))

DOC = Document()

# ---------- оформление ----------
sec = DOC.sections[0]
sec.top_margin = Cm(2)
sec.bottom_margin = Cm(2)
sec.left_margin = Cm(2.5)
sec.right_margin = Cm(1.5)

style = DOC.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(12)
style.paragraph_format.line_spacing = 1.15
style.paragraph_format.space_after = Pt(4)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


def p(text="", bold=False, italic=False, size=None, align=None, space_after=4):
    par = DOC.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if align is not None:
        par.alignment = align
    par.paragraph_format.space_after = Pt(space_after)
    return par


def h(text, level=1):
    par = DOC.add_heading(level=level)
    run = par.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(16 if level == 1 else 13)
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = True
    par.paragraph_format.space_before = Pt(12)
    par.paragraph_format.space_after = Pt(6)
    return par


def bullets(items):
    for item in items:
        par = DOC.add_paragraph(item, style="List Bullet")
        par.paragraph_format.space_after = Pt(2)


def code(text):
    for line in text.strip("\n").splitlines() or [""]:
        par = DOC.add_paragraph()
        par.paragraph_format.space_after = Pt(0)
        par.paragraph_format.space_before = Pt(0)
        par.paragraph_format.line_spacing = 1.0
        par.paragraph_format.left_indent = Cm(0.5)
        run = par.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        par._p.get_or_add_pPr().append(shd)


def caption(text):
    par = DOC.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run(text)
    run.italic = True
    run.font.size = Pt(10)
    par.paragraph_format.space_after = Pt(8)


def table(headers, rows, widths=None):
    t = DOC.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, name in enumerate(headers):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(str(name))
        run.bold = True
        run.font.size = Pt(10.5)
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(10.5)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    DOC.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(name, cap, width=16.0):
    path = FIG / name
    if path.exists():
        DOC.add_picture(str(path), width=Cm(width))
        DOC.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption(cap)


# ---------- титульный лист ----------
p("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
p("РОССИЙСКОЙ ФЕДЕРАЦИИ", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
p()
p("ОТЧЁТ", bold=True, size=20, align=WD_ALIGN_PARAGRAPH.CENTER)
p("по практической работе № 1", size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
p()
p("Ансамбли. Стекинг", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER)
p()
p("Дисциплина: «Методы и алгоритмы поиска и оценки программных решений»",
  align=WD_ALIGN_PARAGRAPH.CENTER)
p()
p()
p("Выполнил(а): ______________________________", align=WD_ALIGN_PARAGRAPH.RIGHT)
p("Группа: ______________________________", align=WD_ALIGN_PARAGRAPH.RIGHT)
p("Проверил(а): ______________________________", align=WD_ALIGN_PARAGRAPH.RIGHT)
p()
p()
p("2026 г.", align=WD_ALIGN_PARAGRAPH.CENTER)
DOC.add_page_break()

# ---------- цель и задание ----------
h("1. Цель работы")
p("Изучить ансамблевые методы машинного обучения на примере стекинга и голосования, "
  "научиться интерпретировать финальную модель стекинга и исследовать влияние "
  "параметров ансамбля на качество классификации.")

h("2. Задание")
bullets([
    "Воспроизвести пример с построением разделяющей поверхности (функция Div_plate), "
    "исправив ошибку вызова sns.scatterplot.",
    "Посмотреть коэффициенты логистической регрессии финальной модели стекинга и "
    "определить, результаты какого классификатора из ансамбля более важны.",
    "Попробовать другие данные, другие модели и другие параметры моделей.",
])

h("3. Краткие теоретические сведения")
p("Стекинг (stacking) — способ объединения нескольких моделей, при котором "
  "предсказания базовых моделей подаются на вход ещё одной модели (мета-модели). "
  "В scikit-learn реализованы классы StackingClassifier и StackingRegressor. "
  "Основные аргументы: estimators (список пар «имя — модель»), final_estimator "
  "(по умолчанию LogisticRegression для классификации и RidgeCV для регрессии), "
  "cv (число разбиений кросс-валидации), stack_method (способ получения результата "
  "базовой модели: auto, predict_proba, decision_function, predict), verbose, "
  "passthrough (передавать ли мета-модели исходные признаки).")
p("После обучения доступны атрибуты estimators_ (обученные базовые модели), "
  "final_estimator_ (обученная мета-модель), named_estimators_ (доступ к моделям по "
  "имени) и classes_. Методы fit и predict работают так же, как у обычных моделей. "
  "Кроме стекинга, в scikit-learn реализованы VotingClassifier и VotingRegressor, "
  "в которых итоговое решение принимается голосованием базовых моделей.")

h("4. Среда выполнения")
table(["Компонент", "Версия"], [
    ["Python", "3.13"],
    ["scikit-learn", sklearn.__version__],
    ["seaborn", seaborn.__version__],
    ["numpy / pandas / matplotlib", "актуальные версии из окружения"],
])
p("Расчёты выполнялись в виртуальном окружении; ноутбук practice1.ipynb с полным "
  "кодом и выводами прилагается к отчёту.", italic=True, size=10)

# ---------- ход работы ----------
h("5. Ход работы")

h("5.1. Данные", 2)
p("С помощью make_classification сгенерированы 10 000 объектов с двумя признаками и "
  "двумя классами. Доля объектов с «перевёрнутой» меткой (flip_y) равна 0,2, то есть "
  "в данных 20 % шума; class_sep = 2. Выборка разделена на обучающую (67 %) и "
  "тестовую (33 %).")
figure("01_data.png", "Рис. 1. Обучающая выборка при уровне шума 20 %", 12)

h("5.2. Ошибка в методичке и её исправление", 2)
p("В методичке используется вызов sns.scatterplot с позиционными аргументами:")
code("sns.scatterplot(X_train[:, 0], X_train[:, 1], hue=y_train, ax=ax1)")
p("В современных версиях seaborn такой вызов приводит к ошибке TypeError: "
  "scatterplot() takes from 0 to 1 positional arguments but 2 positional arguments "
  "were given. Причина — переход на явные именованные аргументы x и y. "
  "Исправленный вариант:")
code("sns.scatterplot(x=X_train[:, 0], y=X_train[:, 1], hue=y_train, ax=ax1)")
p("После исправления график строится корректно (рис. 2), а функция Div_plate "
  "работает без ошибок.")
figure("02_fixed_scatter.png", "Рис. 2. Исправленный вызов sns.scatterplot", 11)

h("5.3. Базовые модели", 2)
p("В качестве базовых моделей использованы метод опорных векторов (SVC с "
  "probability=True), логистическая регрессия и дерево решений (max_depth=4). "
  "Дополнительно обучен случайный лес из 200 деревьев.")
rows = [[r["модель"], f"{r['accuracy']:.4f}"] for r in data["base_accuracy"]]
table(["Модель", "Accuracy"], rows, [8, 4])
p("Одиночные модели показывают различное качество; ансамбль должен объединить их "
  "сильные стороны.", italic=True, size=10)

h("5.4. Стекинг", 2)
p("Собран StackingClassifier из трёх базовых моделей; финальная модель — "
  "логистическая регрессия, кросс-валидация cv=5, passthrough=False. На рис. 3 "
  "показаны данные и разделяющая поверхность стекинга, красными крестиками отмечены "
  "ошибки на тестовой выборке.")
figure("03_stacking.png", "Рис. 3. Разделяющая поверхность стекинга", 16)
p(f"Accuracy стекинга на тестовой выборке: {data['stack_accuracy']:.4f}.")

h("5.5. Анализ коэффициентов финальной модели", 2)
p("Финальная логистическая регрессия получает по одному признаку от каждой базовой "
  "модели (out-of-fold предсказание), поэтому у неё три коэффициента. "
  "Знак коэффициента показывает направление влияния, а модуль — силу влияния.")
rows = [[r["модель"], f"{r['коэффициент']:.4f}", f"{r['|коэффициент|']:.4f}"]
        for r in data["coef"]]
table(["Базовая модель", "Коэффициент", "|Коэффициент|"], rows, [7, 4, 4])
figure("04_stacking_coef.png", "Рис. 4. Коэффициенты финальной модели стекинга", 12)
p(f"Наибольший по модулю коэффициент имеет модель {data['most_important']}, "
  f"следовательно, её результаты для данной задачи наиболее важны для итогового "
  f"решения стекинга. Свободный член финальной модели: {data['intercept']:.4f}.")

h("5.6. Голосование", 2)
p("Для сравнения обучены VotingClassifier с мягким (по вероятностям) и жёстким "
  "(по меткам классов) голосованием на тех же базовых моделях.")
table(["Вариант", "Accuracy"], [
    ["Voting (soft)", f"{data['voting']['soft']:.4f}"],
    ["Voting (hard)", f"{data['voting']['hard']:.4f}"],
    ["Stacking", f"{data['stack_accuracy']:.4f}"],
], [8, 4])
figure("05_voting_soft.png", "Рис. 5. Мягкое голосование", 16)

h("5.7. Влияние уровня шума", 2)
p("Качество моделей проверено при flip_y = 0; 0,05; 0,1; 0,2; 0,3; 0,4. "
  "Результаты приведены в таблице и на рис. 6.")
noise = data["noise"]
headers = ["flip_y", "SVC", "LogReg", "Tree", "Stacking", "Voting soft"]
rows = [[f"{r['flip_y']:.2f}"] + [f"{r[c]:.4f}" for c in
         ["SVC", "LogReg", "Tree", "Stacking", "Voting_soft"]] for r in noise]
table(headers, rows, [2.2, 2.4, 2.4, 2.4, 2.6, 2.8])
figure("07_noise.png", "Рис. 6. Зависимость accuracy от уровня шума", 14)
low = noise[0]
high = noise[-1]
p(f"Без шума все модели показывают практически одинаковое качество "
  f"(stacking: {low['Stacking']:.4f}, voting: {low['Voting_soft']:.4f}). "
  f"При максимальном шуме 40 % accuracy стекинга составляет {high['Stacking']:.4f}, "
  f"мягкого голосования — {high['Voting_soft']:.4f}, дерева решений — "
  f"{high['Tree']:.4f}. На этом простом двумерном наборе ансамбли не дают "
  f"значимого выигрыша над лучшей одиночной моделью, но и не уступают ей.")

h("5.8. Устойчивость на разных выборках", 2)
p("Чтобы исключить случайность одного разбиения, эксперимент повторён на пяти "
  "разных выборках (random_state = 1…5, по 3000 объектов, flip_y = 0,2). "
  "В таблице — среднее и стандартное отклонение accuracy.")
table(["Модель", "Среднее accuracy", "Стандартное отклонение"],
      [[r["модель"], f"{r['mean_accuracy']:.4f}", f"{r['std']:.4f}"]
       for r in data["stability"]], [6, 4, 4])

h("5.9. Другие параметры ансамбля", 2)
p("Проверено влияние параметров: число разбиений кросс-валидации (cv=3 и cv=5), "
  "передача исходных признаков мета-модели (passthrough=True) и замена финальной "
  "модели на дерево решений.")
table(["Вариант", "Accuracy"],
      [[r["вариант"], f"{r['accuracy']:.4f}"] for r in data["variants"]], [8, 4])

# ---------- ответы ----------
h("6. Ответы на вопросы задания")
coef_sorted = data["coef"]
coef_text = ", ".join(f"{r['модель']}: {r['коэффициент']:+.3f}" for r in coef_sorted)
p("Вопрос 1. Результаты какого классификатора из ансамбля более важны?")
p(f"Коэффициенты финальной логистической регрессии: {coef_text}. "
  f"Наибольший вклад вносит модель {data['most_important']} — у неё максимальный "
  f"модуль коэффициента. Это означает, что при принятии итогового решения стекинг "
  f"в первую очередь опирается на её предсказания; остальные модели корректируют "
  f"результат.")
p("Вопрос 2. Другие данные, модели и параметры.")
p("Дополнительно исследованы: случайный лес как одиночная модель; уровень шума "
  "flip_y от 0 до 0,4; мягкое и жёсткое голосование; cv=3 и cv=5; passthrough=True; "
  "финальная модель — дерево решений; повторение на пяти разных выборках. "
  "На простом двумерном наборе ансамбли не дают значимого прироста над лучшей "
  "одиночной моделью, но показывают стабильный результат на разных выборках, а "
  "параметры cv и passthrough почти не меняют accuracy.")

# ---------- выводы ----------
h("7. Выводы")
bullets([
    "Ошибка из методички связана с изменением API seaborn: аргументы x и y нужно "
    "передавать по имени; после исправления пример полностью воспроизводится.",
    "Стекинг объединяет out-of-fold предсказания базовых моделей; коэффициенты "
    "финальной логистической регрессии позволяют количественно оценить вклад каждой "
    "модели ансамбля (в данном эксперименте наибольший вклад у дерева решений).",
    "На простых двумерных данных с сильным шумом в метках ансамбли и лучшая одиночная "
    "модель показывают близкое качество; при повторении на пяти выборках ансамбли "
    "дают стабильный результат без заметного роста дисперсии.",
    "Параметры cv, passthrough и выбор final_estimator на этом наборе почти не меняют "
    "accuracy: данные хорошо разделимы, поэтому все варианты выходят на один уровень "
    "качества.",
])

h("8. Источники")
bullets([
    "Документация scikit-learn: StackingClassifier, VotingClassifier — "
    "https://scikit-learn.org/stable/modules/ensemble.html",
    "Документация seaborn: scatterplot — https://seaborn.pydata.org/generated/seaborn.scatterplot.html",
    "Материалы методички по практике 1.",
])

out = BASE / "Отчёт_Практика_1.docx"
DOC.save(out)
print("Сохранено:", out)
