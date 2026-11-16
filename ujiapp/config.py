# -*- coding: utf-8 -*-
"""!
@file config.py
@brief Единая конфигурация исследовательской программы UJIndoorLoc.

@details Все «магические» константы, которые раньше жили в шапках
floor_point_viewer.py и uji_svd_ap_selection.py, собраны здесь.
Остальные модули импортируют их отсюда, поэтому поменять параметр достаточно
в одном месте. Значения по умолчанию совпадают с исходными скриптами, так что
визуал и результаты не меняются.
"""

import os
import sys

# ----------------------------- данные ------------------------------------


def is_frozen() -> bool:
    """!
    @brief Запущена ли программа как собранный exe (PyInstaller).
    @return True для собранной программы, False при запуске из исходников.
    """
    return bool(getattr(sys, "frozen", False))


def app_dir() -> str:
    """!
    @brief Каталог программы, рядом с которым ищется папка data.
    @details Из исходников это каталог с main.py (над пакетом ujiapp).
    В собранном exe это каталог самого exe, а не временная или служебная
    папка PyInstaller (_internal), поэтому data/ кладётся рядом с UJIApp.exe.
    @return Абсолютный путь к каталогу.
    """
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_base_dirs() -> list:
    """!
    @brief Каталоги, относительно которых ищутся пути к CSV.
    @details Из исходников: сначала текущий каталог, затем каталог программы
    (как было всегда). В собранном exe: сначала каталог exe, затем текущий,
    потому что при двойном щелчке или запуске через ярлык текущий каталог
    бывает любым.
    @return Список каталогов без повторов.
    """
    try:
        cwd = os.getcwd()
    except OSError:                       # текущая папка могла исчезнуть
        cwd = None
    order = [app_dir(), cwd] if is_frozen() else [cwd, app_dir()]
    out = []
    for d in order:
        if d and d not in out:
            out.append(d)
    return out


## @brief Путь к обучающей выборке (SPACEID осмыслен только для training).
## @details Если файл не найден относительно текущего каталога, загрузчик
## ищет его ещё и рядом с main.py (в собранном exe — сначала рядом с exe),
## а регистр букв в имени не учитывает. См. data_base_dirs().
CSV_PATH = "./data/trainingData.csv"

## @brief Путь к валидационной выборке (нужна только окну исследования).
VAL_CSV_PATH = "./data/ValidationData.csv"

## @brief Служебное значение UJIndoorLoc «WAP не обнаружен».
NOT_DETECTED = 100

## @brief Нижняя граница RSSI, дБм: «не обнаружен» заменяется на неё при
## нормализации в [0, 1] (как RSSI_FLOOR в SVD-скрипте).
RSSI_FLOOR = -105.0

## @brief Необязательные метаданные, которые показывает окно вектора RSSI.
OPTIONAL_META = ("SPACEID", "RELATIVEPOSITION", "USERID", "PHONEID", "TIMESTAMP")

# ----------------------------- окно точек --------------------------------

## @brief Сколько точек этажа показывать за раз (значение спинбокса по умолчанию).
POINTS_PER_VIEW = 300

## @brief Как выбирать точки, если их больше лимита: "random" | "first".
SAMPLE_MODE = "random"

## @brief Зерно генератора случайной выборки точек.
RANDOM_SEED = 42

## @brief Красить точки по числу обнаруженных WAP.
COLOR_BY_COVERAGE = True

## @brief Подпись пункта «все помещения» в списке SPACEID.
ALL = "(все)"

# ----------------------------- heatmap класса ----------------------------

## @brief Палитра тепловой карты RSSI.
HEAT_CMAP = "viridis"

## @brief Шкала RSSI тепловой карты, дБм (диапазон UJIndoorLoc).
HEAT_RSSI_RANGE = (-104, 0)

## @brief По умолчанию столбцы heatmap — только WAP, видимые в классе.
HEAT_ONLY_SEEN = True

## @brief Сортировка WAP по умолчанию: "mean" | "freq" | "index".
HEAT_WAP_SORT = "mean"

## @brief Подписи режимов сортировки WAP для выпадающего списка.
WAP_SORT_LABELS = {"mean": "по среднему RSSI", "freq": "по частоте обнаружения",
                   "index": "по номеру WAP"}

## @brief Короткие подписи значений RELATIVEPOSITION.
RELPOS_SHORT = {1: "внутри", 2: "у двери"}

# ----------------------------- исследование ------------------------------

## @brief Размерности M пространства отобранных по Фишеру WAP; 520 — полная
## матрица (эталон), как M_GRID в uji_svd_ap_selection.py.
M_GRID = [8, 16, 32, 64, 96, 128, 192, 256, 520]

## @brief Ранги r — число базисных векторов класса (всегда r < M).
RANKS = [1, 3, 5, 7, 10, 15, 20, 30]

## @brief Повторов замера времени распознавания (берётся медиана).
TIMING_REPEATS = 5

## @brief Устройство для параллельного распознавания: "auto" (CUDA, затем
## Apple MPS, затем CPU), "cuda", "mps" или "cpu".
PARALLEL_DEVICE = "auto"

## @brief Сколько отпечатков распознавать по одному при замере задержки
## «один отпечаток — один ответ».
PARALLEL_SINGLE = 200

## @brief Прогревочных вызовов перед замером (первый вызов на GPU включает
## загрузку и компиляцию ядер).
PARALLEL_WARMUP = 3
