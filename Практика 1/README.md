# Практика 1. Ансамбли: стекинг и голосование

## Что в папке

| Файл | Назначение |
|------|------------|
| `Отчёт_Практика_1.docx` | готовый отчёт по работе (DOCX) |
| `practice1.ipynb` | выполненный ноутбук со всем кодом, выводами и графиками |
| `results.json` | числовые результаты, использованные в отчёте |
| `figures/` | графики, вставленные в отчёт |
| `build_notebook.py` | скрипт, собирающий ноутбук |
| `build_report.py` | скрипт, собирающий DOCX-отчёт |

## Как воспроизвести

```powershell
# из папки "Практика 1"
$py = "D:\ml_practices_env\venv\Scripts\python.exe"
& $py build_notebook.py
& $py -m nbconvert --to notebook --execute --inplace practice1.ipynb --ExecutePreprocessor.timeout=2400 --ExecutePreprocessor.kernel_name=python3
& $py build_report.py
```

## Кратко о работе

- Исправлена ошибка `sns.scatterplot(...)` из методички (позиционные `x`, `y` → именованные).
- Обучены базовые модели (SVC, логистическая регрессия, дерево решений, случайный лес).
- Построен `StackingClassifier` (cv=5), проанализированы коэффициенты финальной логистической регрессии.
- Сравнены стекинг и `VotingClassifier` (soft/hard), исследовано влияние шума (`flip_y`), `cv`, `passthrough` и финальной модели.
