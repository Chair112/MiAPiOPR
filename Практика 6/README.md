# Практика 6. Свёрточная сеть для распознавания цифр MNIST на Keras

## Что в папке

| Файл | Назначение |
|------|------------|
| `Отчёт_Практика_6.docx` | готовый отчёт по работе (DOCX) |
| `practice6.ipynb` | выполненный ноутбук со всем кодом, выводами и графиками |
| `results.json` | числовые результаты, использованные в отчёте |
| `figures/` | графики, вставленные в отчёт |
| `build_notebook.py` | скрипт, собирающий ноутбук |
| `build_report.py` | скрипт, собирающий DOCX-отчёт |

## Как воспроизвести

```powershell
# из папки "Практика 6"
$py = "D:\ml_practices_env\venv\Scripts\python.exe"
& $py build_notebook.py
& $py -m nbconvert --to notebook --execute --inplace practice6.ipynb --ExecutePreprocessor.timeout=3000 --ExecutePreprocessor.kernel_name=python3
& $py build_report.py
```

Данные MNIST кэшируются в `D:\ml_practices_env\data\keras` (переменная `KERAS_HOME`).

## Кратко о работе

- Собрана CNN по методичке: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dropout(0.5) → Dense(10), 34 826 параметров.
- Обучение ограничено 6 эпохами вместо 15 (указано в отчёте); accuracy на тесте 0,9886.
- Построены кривые обучения, матрица ошибок, примеры ошибок и наименее уверенных предсказаний.
- Сравнены варианты без Dropout, с Dropout 0,3, с одним и с тремя свёрточными слоями.
- Визуализированы ядра первого слоя и карты активации.
