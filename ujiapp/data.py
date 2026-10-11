# -*- coding: utf-8 -*-
"""!
@file data.py
@brief Библиотека подгрузки и нормализации данных UJIndoorLoc.

@details Здесь три класса:
- UjiColumns — какие столбцы CSV что означают (WAP, координаты, здание…);
- UjiDataset — загруженная таблица и все выборки, которые нужны окнам и
  исследованию: точки этажа, комнаты, классы (здание, этаж), метки,
  пользователи;
- UjiDataLoader — поиск файла и чтение CSV;
- RssiNormalizer — нормализация RSSI для исследования (полный 520-мерный
  вектор и compact-вектор). Сами формулы лежат в math_core.RssiMath, здесь
  они только применяются с параметрами датасета.
"""

import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config
from .math_core import RssiMath


def find_col(cols: Sequence[str], name: str) -> str:
    """!
    @brief Ищет обязательный столбец без учёта регистра.
    @param cols Имена столбцов CSV.
    @param name Искомое имя в верхнем регистре, например "FLOOR".
    @return Имя столбца, как оно записано в CSV.
    @exception KeyError Если столбца нет.
    """
    for c in cols:
        if c.upper() == name:
            return c
    raise KeyError(f"Не найден обязательный столбец {name}")


def find_col_opt(cols: Sequence[str], name: str) -> Optional[str]:
    """!
    @brief Ищет необязательный столбец без учёта регистра.
    @param cols Имена столбцов CSV.
    @param name Искомое имя в верхнем регистре.
    @return Имя столбца или None, если его нет.
    """
    for c in cols:
        if c.upper() == name:
            return c
    return None


@dataclass
class UjiColumns:
    """!
    @brief Соответствие смысловых полей столбцам CSV.
    """
    ## @brief Имена 520 столбцов WAP001..WAP520.
    wap: List[str]
    ## @brief Столбец LONGITUDE.
    lon: str
    ## @brief Столбец LATITUDE.
    lat: str
    ## @brief Столбец FLOOR.
    floor: str
    ## @brief Столбец BUILDINGID.
    bld: str
    ## @brief Столбец SPACEID или None.
    space: Optional[str]
    ## @brief Столбец RELATIVEPOSITION или None.
    relpos: Optional[str]
    ## @brief Столбец USERID или None.
    user: Optional[str]

    @classmethod
    def detect(cls, columns: Sequence[str]) -> "UjiColumns":
        """!
        @brief Определяет роли столбцов по заголовку CSV.
        @param columns Заголовок таблицы.
        @return Заполненный UjiColumns.
        @exception SystemExit Если в файле нет ни одного столбца WAP*.
        """
        cols = list(columns)
        wap = [c for c in cols if c.upper().startswith("WAP")]
        if not wap:
            raise SystemExit("В файле нет столбцов WAP*. Проверьте CSV_PATH/формат.")
        return cls(wap=wap,
                   lon=find_col(cols, "LONGITUDE"), lat=find_col(cols, "LATITUDE"),
                   floor=find_col(cols, "FLOOR"), bld=find_col(cols, "BUILDINGID"),
                   space=find_col_opt(cols, "SPACEID"),
                   relpos=find_col_opt(cols, "RELATIVEPOSITION"),
                   user=find_col_opt(cols, "USERID"))


class UjiDataset:
    """!
    @brief Таблица UJIndoorLoc и производные от неё выборки.

    @details Индекс таблицы сбрасывается в 0..N-1, поэтому номер строки
    («точка № k» в интерфейсе) совпадает с позицией в numpy-массивах.
    Класс в смысле исследования — пара (BUILDINGID, FLOOR), в UJIndoorLoc их 13;
    числовая метка класса = BUILDINGID * 10 + FLOOR.
    """

    def __init__(self, df: pd.DataFrame, path: str = ""):
        """!
        @brief Оборачивает уже прочитанный DataFrame.
        @param df Таблица в формате UJIndoorLoc.
        @param path Путь, откуда она прочитана (для сообщений).
        """
        ## @brief Таблица с индексом 0..N-1.
        self.df = df.reset_index(drop=True)
        ## @brief Роли столбцов.
        self.cols = UjiColumns.detect(self.df.columns)
        ## @brief Путь к исходному файлу.
        self.path = path
        self._wap_matrix: Optional[np.ndarray] = None

    # ------------------------------ свойства ------------------------------
    @property
    def wap_cols(self) -> List[str]:
        """!
        @brief Имена столбцов WAP.
        @return Список из 520 имён.
        """
        return self.cols.wap

    def __len__(self) -> int:
        """!
        @brief Число записей.
        @return len(df).
        """
        return len(self.df)

    @property
    def shape(self) -> Tuple[int, int]:
        """!
        @brief Форма полной таблицы (как печатал исходный скрипт: rows x cols).
        @return df.shape.
        """
        return self.df.shape

    def wap_matrix(self) -> np.ndarray:
        """!
        @brief Сырые RSSI всех точек (N x 520), float64, со значением 100.
        @details Результат кэшируется: матрица строится один раз.
        @return Матрица RSSI.
        """
        if self._wap_matrix is None:
            self._wap_matrix = self.df[self.cols.wap].to_numpy(dtype=np.float64)
        return self._wap_matrix

    def labels(self) -> np.ndarray:
        """!
        @brief Метки классов BUILDINGID * 10 + FLOOR.
        @return Целочисленный вектор длины N.
        """
        return (self.df[self.cols.bld].to_numpy() * 10
                + self.df[self.cols.floor].to_numpy()).astype(int)

    def users(self) -> np.ndarray:
        """!
        @brief Вектор USERID.
        @return Массив длины N.
        @exception KeyError Если в таблице нет USERID.
        """
        if self.cols.user is None:
            raise KeyError("В таблице нет столбца USERID")
        return self.df[self.cols.user].to_numpy()

    def unique_values(self, col: Optional[str]) -> List[int]:
        """!
        @brief Отсортированные уникальные значения столбца как int.
        @param col Имя столбца; None даёт пустой список.
        @return Список значений.
        """
        if col is None:
            return []
        return sorted(int(v) for v in self.df[col].unique())

    # ------------------------------ каскад выбора -------------------------
    def buildings(self) -> List[int]:
        """!
        @brief Номера зданий.
        @return Отсортированный список BUILDINGID.
        """
        return sorted(int(b) for b in self.df[self.cols.bld].unique())

    def floors_of(self, bld: int) -> List[int]:
        """!
        @brief Этажи здания.
        @param bld BUILDINGID.
        @return Отсортированный список FLOOR, встречающихся в здании.
        """
        return sorted(int(f) for f in
                      self.df.loc[self.df[self.cols.bld] == bld, self.cols.floor].unique())

    def _class_mask(self, bld: int, flr: int) -> pd.Series:
        """!
        @brief Маска строк класса (здание, этаж).
        @param bld BUILDINGID.
        @param flr FLOOR.
        @return Булева серия.
        """
        return (self.df[self.cols.bld] == bld) & (self.df[self.cols.floor] == flr)

    def spaces_of(self, bld: int, flr: int) -> List[int]:
        """!
        @brief Помещения (SPACEID) на этаже.
        @param bld BUILDINGID.
        @param flr FLOOR.
        @return Отсортированный список SPACEID; пустой, если столбца нет.
        """
        if self.cols.space is None:
            return []
        return sorted(int(s) for s in
                      self.df.loc[self._class_mask(bld, flr), self.cols.space].unique())

    def floor_indices(self, bld: int, flr: int) -> np.ndarray:
        """!
        @brief Номера строк всех точек этажа (= класса).
        @param bld BUILDINGID.
        @param flr FLOOR.
        @return Массив индексов.
        """
        return self.df.index[self._class_mask(bld, flr)].to_numpy()

    def room_indices(self, bld: int, flr: int, space: int) -> np.ndarray:
        """!
        @brief Номера строк точек одной комнаты.
        @param bld BUILDINGID.
        @param flr FLOOR.
        @param space SPACEID.
        @return Массив индексов.
        """
        mask = self._class_mask(bld, flr) & (self.df[self.cols.space] == space)
        return self.df.index[mask].to_numpy()

    def classes(self) -> List[Tuple[int, int]]:
        """!
        @brief Все классы: пары (BUILDINGID, FLOOR), отсортированные.
        @return Список пар.
        """
        pairs = self.df[[self.cols.bld, self.cols.floor]].drop_duplicates()
        return sorted((int(b), int(f)) for b, f in pairs.itertuples(index=False))

    # ------------------------------ доступ к значениям --------------------
    def coords(self, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """!
        @brief Координаты точек.
        @param idx Номера строк.
        @return (LONGITUDE, LATITUDE) как numpy-массивы.
        """
        return (self.df.loc[idx, self.cols.lon].to_numpy(),
                self.df.loc[idx, self.cols.lat].to_numpy())

    def rssi(self, idx: np.ndarray) -> np.ndarray:
        """!
        @brief Сырые RSSI выбранных строк (как в исходном viewer: через pandas).
        @param idx Номера строк.
        @return Матрица (len(idx) x 520), float.
        """
        return self.df.loc[idx, self.cols.wap].to_numpy(dtype=float)

    def column_values(self, idx: np.ndarray, col: str) -> np.ndarray:
        """!
        @brief Значения одного столбца для выбранных строк.
        @param idx Номера строк.
        @param col Имя столбца.
        @return numpy-массив.
        """
        return self.df.loc[idx, col].to_numpy()

    def value(self, row: int, col: str):
        """!
        @brief Одно значение таблицы.
        @param row Номер строки.
        @param col Имя столбца.
        @return Значение ячейки.
        """
        return self.df.at[row, col]

    def row(self, row: int) -> pd.Series:
        """!
        @brief Строка таблицы целиком.
        @param row Номер строки.
        @return pandas.Series.
        """
        return self.df.loc[row]

    def meta_column(self, name: str) -> Optional[str]:
        """!
        @brief Имя необязательного метаданного столбца (SPACEID, USERID…).
        @param name Имя в верхнем регистре.
        @return Имя столбца или None.
        """
        return find_col_opt(self.df.columns, name)


class UjiDataLoader:
    """!
    @brief Поиск и чтение CSV-файлов UJIndoorLoc.

    @details Путь ищется сначала относительно текущего каталога, затем
    относительно каталога программы (где лежит main.py). Регистр имени файла
    не учитывается: trainingData.csv и TrainingData.csv считаются одним файлом
    (на Linux это важно, на macOS файловая система и так не различает регистр).
    """

    def __init__(self, base_dirs: Optional[Sequence[str]] = None):
        """!
        @brief Создаёт загрузчик.
        @param base_dirs Каталоги для поиска относительных путей. По умолчанию
        текущий каталог и каталог над пакетом ujiapp.
        """
        if base_dirs is None:
            app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            base_dirs = [os.getcwd(), app_dir]
        ## @brief Каталоги поиска.
        self.base_dirs = list(base_dirs)

    def resolve(self, path: str) -> Optional[str]:
        """!
        @brief Находит существующий файл по пути.
        @param path Абсолютный или относительный путь.
        @return Реальный путь к файлу или None.
        """
        candidates = [path] if os.path.isabs(path) else \
            [os.path.join(b, path) for b in self.base_dirs]
        for cand in candidates:
            if os.path.isfile(cand):
                return cand
            folder, name = os.path.split(cand)
            if os.path.isdir(folder or "."):
                for f in os.listdir(folder or "."):
                    if f.lower() == name.lower():
                        return os.path.join(folder, f)
        return None

    def load(self, path: str) -> UjiDataset:
        """!
        @brief Читает CSV и создаёт UjiDataset.
        @param path Путь к CSV.
        @return Датасет.
        @exception FileNotFoundError Если файл не найден.
        """
        real = self.resolve(path)
        if real is None:
            raise FileNotFoundError(
                f"Не найден файл {path}. Скачайте UJIndoorLoc и положите "
                "trainingData.csv и ValidationData.csv в каталог data/.")
        return UjiDataset(pd.read_csv(real), real)


class RssiNormalizer:
    """!
    @brief Нормализация RSSI для SVD-исследования.

    @details Хранит параметры датасета (значение «не обнаружен» и нижнюю
    границу RSSI) и применяет к матрицам формулы из math_core:
    - full(): 520 признаков -> [0, 1] -> нормирование строк по энергии;
    - unit(): только перевод в [0, 1] (для оценок Фишера);
    - compact_class(): матрица класса в compact-виде и её Mmax;
    - compact_samples(): произвольные отпечатки, приведённые к заданному Mmax.
    """

    def __init__(self, not_detected: int = config.NOT_DETECTED,
                 rssi_floor: float = config.RSSI_FLOOR):
        """!
        @brief Создаёт нормализатор.
        @param not_detected Служебное значение «не обнаружен».
        @param rssi_floor Нижняя граница RSSI, дБм.
        """
        ## @brief Значение «не обнаружен».
        self.not_detected = not_detected
        ## @brief Нижняя граница RSSI, дБм.
        self.rssi_floor = rssi_floor

    def unit(self, raw: np.ndarray) -> np.ndarray:
        """!
        @brief Перевод сырых RSSI в [0, 1] без нормирования строк.
        @param raw Матрица сырых RSSI.
        @return Матрица той же формы.
        """
        return RssiMath.to_unit_range(raw, self.not_detected, self.rssi_floor)

    def full(self, raw: np.ndarray) -> np.ndarray:
        """!
        @brief Полное представление: [0, 1] и единичная энергия строк.
        @param raw Матрица сырых RSSI (N x 520).
        @return Матрица (N x 520).
        """
        return RssiMath.normalize_energy(self.unit(raw))

    def detected_counts(self, raw: np.ndarray) -> np.ndarray:
        """!
        @brief Число обнаруженных WAP в каждой строке.
        @param raw Матрица сырых RSSI.
        @return Вектор счётчиков.
        """
        return RssiMath.detected_counts(raw, self.not_detected)

    def compact_class(self, raw_class: np.ndarray) -> Tuple[np.ndarray, int, np.ndarray]:
        """!
        @brief Compact-матрица одного класса.
        @details Mmax класса = максимум числа обнаруженных AP по его
        измерениям. Каждая строка упаковывается RssiMath.compact_rows() до
        длины Mmax и нормируется по энергии.
        @param raw_class Сырые RSSI всех train-измерений класса (Nc x 520).
        @return (X, Mmax, counts): матрица Nc x Mmax, Mmax и вектор счётчиков.
        """
        counts = self.detected_counts(raw_class)
        mmax = int(counts.max()) if len(counts) else 0
        x = RssiMath.compact_rows(raw_class, mmax, self.not_detected, self.rssi_floor)
        if mmax == 0:
            return x, mmax, counts
        return RssiMath.normalize_energy(x), mmax, counts

    def compact_samples(self, raw: np.ndarray, mmax: int) -> np.ndarray:
        """!
        @brief Приводит произвольные отпечатки к размерности Mmax класса.
        @param raw Сырые RSSI (N x 520).
        @param mmax Целевая длина.
        @return Матрица (N x mmax) с единичной энергией строк.
        """
        x = RssiMath.compact_rows(raw, mmax, self.not_detected, self.rssi_floor)
        if mmax == 0:
            return x
        return RssiMath.normalize_energy(x)
