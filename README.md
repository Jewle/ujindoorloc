# Мультипликативное разложение отпечатка RSSI

Разложение одного измерения UJIIndoorLoc: 520 WAP, 520 = 8·5·13.

    pip install -r requirements.txt
    python3 main.py

В окне выбираются здание/этаж, комната и измерение. Слева — шаги разложения
с числами, справа — вектор и образующие функции. Пустые строки на графиках
φ0 и φ1 — нулевые выборки, для них φ = (1, 0, …, 0).

- `decomposition.py` — разложение и сборка;
- `fingerprints.py` — чтение данных и нормирование;
- `main.py` — окно;
- `test_decomposition.py` — проверки: `python3 -m pytest`.

Данные: `data/trainingData.csv`, другой файл — `python3 main.py путь.csv`.
