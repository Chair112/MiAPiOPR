# Практика 7. Методы оптимизации

## Что в папке

| Файл | Назначение |
|------|------------|
| `Отчёт_Практика_7.docx` | готовый отчёт по работе (DOCX) |
| `practice7.ipynb` | выполненный ноутбук со всем кодом, выводами и графиками |
| `results.json` | числовые результаты, использованные в отчёте |
| `figures/` | графики, вставленные в отчёт |
| `build_notebook.py` | скрипт, собирающий ноутбук |
| `build_report.py` | скрипт, собирающий DOCX-отчёт |

## Как воспроизвести

```powershell
# из папки "Практика 7"
$py = "D:\ml_practices_env\venv\Scripts\python.exe"
& $py build_notebook.py
& $py -m nbconvert --to notebook --execute --inplace practice7.ipynb --ExecutePreprocessor.timeout=3000 --ExecutePreprocessor.kernel_name=python3
& $py build_report.py
```

Fashion-MNIST кэшируется в `D:\ml_practices_env\data\keras` (переменная `KERAS_HOME`).

## Кратко о работе

- Построены линии уровня и поверхность функции Розенброка, показана связь производной и касательной.
- Вручную реализованы восемь оптимизаторов: SGD, SGD-sign, Momentum, NAG, Adagrad, Adadelta, RMSprop, Adam.
- Сравнены траектории и сходимость: Adam даёт f ≈ 10⁻¹⁴, Momentum/NAG — 10⁻⁸–10⁻⁹, SGD — 6·10⁻⁵, SGD-sign застревает на 10⁻².
- Построены три расписания шага обучения.
- На Fashion-MNIST сравнены пять оптимизаторов (MLP, 5 эпох): Adam — 0,8706 на тесте, Momentum — 0,8510, RMSprop — 0,8549, SGD — 0,8128, SGD + ExponentialDecay — 0,8343.
- Исправлена устаревшая конструкция методички: в Keras 3 нет аргумента `decay`, используется `ExponentialDecay`.
