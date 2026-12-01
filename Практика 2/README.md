# Практика 2. Кластеризация

## Что в папке

| Файл | Назначение |
|------|------------|
| `Отчёт_Практика_2.docx` | готовый отчёт по работе (DOCX) |
| `practice2.ipynb` | выполненный ноутбук со всем кодом, выводами и графиками |
| `results.json` | числовые результаты, использованные в отчёте |
| `figures/` | графики, вставленные в отчёт |
| `data/seeds.csv` | набор UCI Seeds (210 образцов, 7 признаков) |
| `build_notebook.py` | скрипт, собирающий ноутбук |
| `build_report.py` | скрипт, собирающий DOCX-отчёт |

## Как воспроизвести

```powershell
# из папки "Практика 2"
$py = "D:\ml_practices_env\venv\Scripts\python.exe"
& $py build_notebook.py
& $py -m nbconvert --to notebook --execute --inplace practice2.ipynb --ExecutePreprocessor.timeout=2400 --ExecutePreprocessor.kernel_name=python3
& $py build_report.py
```

## Кратко о работе

- Сгенерированы три гауссовых кластера; ручной K-means запущен с заведомо неверным `M = 7` — показано дробление естественных групп.
- Число кластеров выбрано по `inertia` (метод локтя) и коэффициенту силуэта: оптимум `k = 3`.
- На наборе `digits` сравнены инициализации `k-means++`, `random` и по главным компонентам, а также K-means, Affinity Propagation, Spectral и Agglomerative clustering.
- Построена дендрограмма для UCI Seeds, выполнен DBSCAN на ирисах с перебором `eps` и `min_samples`.
- Разобран вопрос о разделяющей поверхности DBSCAN: алгоритм не является параметрической моделью, не имеет `predict` и не строит поверхность так, как K-means.
