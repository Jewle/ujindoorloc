# -*- coding: utf-8 -*-
"""!
@file math_core.py
@brief Математическое ядро: все вычисления программы собраны здесь.

@details Модуль не знает ни про Tkinter, ни про matplotlib, ни про pandas.
Он работает только с массивами numpy, поэтому его можно тестировать и
переиспользовать отдельно от интерфейса. Классы ядра:

- RssiMath — операции над сырыми RSSI: маска обнаружения, перевод в [0, 1],
  нормирование по энергии;
- RssiStatistics — статистики для тепловых карт: доля обнаружения WAP,
  средний RSSI по обнаружениям, порядок столбцов;
- RoomStatistics — число измерений и разных точек в каждом помещении,
  номера точек и порядок помещений в списке;
- Geometry — геометрия рамки выделенной комнаты;
- SvdSubspace — ортонормированный базис одного класса через SVD и энергия
  проекции на него;
- SubspaceClassifier — классификатор «ближайшее подпространство» по набору
  базисов классов;
- FisherCriterion — критерий Фишера для каждого WAP и отбор M лучших;
- PrototypeClassifier — эталон класса (среднее его векторов) и
  распознавание по скалярному произведению с эталонами;
- ClassificationMetrics — точность по классу, зданию и этажу, число
  умножений на распознавание;
- StackedSubspaces — базисы всех классов в одном массиве (C x r x M) и
  широкой матрице M x (C*r) для распознавания одним умножением;
- ProjectionKernels — энергии проекции на все классы на CPU: по очереди и
  одним умножением;
- ProjectionCost — число операций и длина критического пути (шагов)
  последовательного и параллельного распознавания;
- TorchDevice, TorchProjector — то же на видеокарте через PyTorch (CUDA
  или Apple MPS), если PyTorch установлен.
"""

import warnings
from typing import Callable, Dict, Tuple

import numpy as np
from numpy.linalg import svd


class RssiMath:
    """!
    @brief Элементарные преобразования векторов RSSI.

    @details Все методы статические и не меняют входные массивы. Отпечаток —
    это строка матрицы (точки x WAP), значение not_detected означает, что
    точка доступа в этом измерении не видна.
    """

    @staticmethod
    def detected_mask(rssi: np.ndarray, not_detected: int) -> np.ndarray:
        """!
        @brief Маска «WAP обнаружен».
        @param rssi Массив RSSI любой формы, дБм, со служебным not_detected.
        @param not_detected Значение «не обнаружен» (в UJIndoorLoc это 100).
        @return Булев массив той же формы: True там, где RSSI != not_detected.
        """
        return rssi != not_detected

    @staticmethod
    def detected_counts(rssi: np.ndarray, not_detected: int) -> np.ndarray:
        """!
        @brief Число обнаруженных WAP в каждом измерении.
        @param rssi Матрица RSSI (точки x WAP).
        @param not_detected Значение «не обнаружен».
        @return Вектор длины «число точек» с количеством RSSI != not_detected.
        """
        return np.sum(rssi != not_detected, axis=1)

    @staticmethod
    def to_unit_range(rssi: np.ndarray, not_detected: int,
                      rssi_floor: float) -> np.ndarray:
        """!
        @brief Перевод RSSI из дБм в отрезок [0, 1].
        @details Шаги:
          1. not_detected заменяется на rssi_floor (самый слабый сигнал);
          2. значения обрезаются в [rssi_floor, 0];
          3. линейно отображаются: rssi_floor -> 0, 0 дБм -> 1.
        @param rssi Массив RSSI, дБм.
        @param not_detected Значение «не обнаружен».
        @param rssi_floor Нижняя граница RSSI, дБм (отрицательное число).
        @return Новый массив float64 той же формы со значениями в [0, 1].
        """
        x = np.array(rssi, dtype=np.float64, copy=True)
        x[x == not_detected] = rssi_floor
        x = np.clip(x, rssi_floor, 0.0)
        return (x - rssi_floor) / (-rssi_floor)

    @staticmethod
    def normalize_energy(x: np.ndarray) -> np.ndarray:
        """!
        @brief Нормирование каждой строки по энергии (евклидовой норме) до 1.
        @details Нулевые строки остаются нулевыми: их норма заменяется на 1,
        чтобы не делить на ноль.
        @param x Матрица (точки x признаки).
        @return Новая матрица, у каждой ненулевой строки ||row||_2 = 1.
        """
        n = np.linalg.norm(x, axis=1, keepdims=True)
        n[n == 0.0] = 1.0
        return x / n

    @staticmethod
    def detected_order(values: np.ndarray, not_detected: int,
                       include_missing: bool) -> np.ndarray:
        """!
        @brief Порядок вывода WAP в окне вектора RSSI.
        @details Сначала обнаруженные WAP по убыванию RSSI, затем (если
        include_missing) необнаруженные в порядке номеров.
        @param values Вектор RSSI одной точки (520 значений).
        @param not_detected Значение «не обнаружен».
        @param include_missing Добавлять ли в конец необнаруженные WAP.
        @return Массив индексов WAP в порядке вывода.
        """
        det_idx = np.where(values != not_detected)[0]
        det_idx = det_idx[np.argsort(-values[det_idx])]
        if not include_missing:
            return det_idx
        nd_idx = np.where(values == not_detected)[0]
        return np.concatenate([det_idx, nd_idx])


class RssiStatistics:
    """!
    @brief Статистики RSSI по столбцам (WAP) для тепловых карт классов.
    """

    @staticmethod
    def seen_columns(det: np.ndarray) -> np.ndarray:
        """!
        @brief Индексы WAP, обнаруженных хотя бы в одной точке.
        @param det Булева маска обнаружения (точки x WAP).
        @return Массив индексов столбцов, где det.any(axis=0).
        """
        return np.arange(det.shape[1])[det.any(axis=0)]

    @staticmethod
    def detection_frequency(det: np.ndarray) -> np.ndarray:
        """!
        @brief Доля точек, в которых виден каждый WAP.
        @details Полоска над тепловой картой: 1 — WAP виден во всех точках класса.
        @param det Булева маска обнаружения (точки x выбранные WAP).
        @return Вектор долей в [0, 1]; для пустой матрицы — нули.
        """
        if det.shape[0] == 0:
            return np.zeros(det.shape[1])
        return det.mean(axis=0)

    @staticmethod
    def mean_detected(vals: np.ndarray, det: np.ndarray) -> np.ndarray:
        """!
        @brief Средний RSSI каждого WAP только по точкам, где он обнаружен.
        @details Столбцы без обнаружений получают -inf, чтобы при сортировке
        по убыванию уйти в конец.
        @param vals Матрица RSSI (точки x выбранные WAP), дБм.
        @param det Булева маска обнаружения той же формы.
        @return Вектор средних, дБм.
        """
        if vals.shape[0] == 0:
            return np.nan_to_num(np.zeros(vals.shape[1]), nan=-np.inf)
        mean = np.where(det, vals, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # столбец без обнаружений
            mean = np.nanmean(mean, axis=0)
        return np.nan_to_num(mean, nan=-np.inf)

    @staticmethod
    def column_order(mean: np.ndarray, freq: np.ndarray, mode: str) -> np.ndarray:
        """!
        @brief Порядок столбцов тепловой карты.
        @param mean Средний RSSI по обнаружениям (см. mean_detected).
        @param freq Доля обнаружения (см. detection_frequency).
        @param mode "mean" — по убыванию среднего RSSI, при равенстве по
        частоте; "freq" — по убыванию частоты, при равенстве по RSSI;
        иначе ("index") — исходный порядок номеров WAP.
        @return Перестановка индексов 0..len(mean)-1.
        """
        if mode == "mean":
            return np.lexsort((-freq, -mean))
        if mode == "freq":
            return np.lexsort((-mean, -freq))
        return np.arange(len(mean))

    @staticmethod
    def group_runs(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """!
        @brief Границы подряд идущих одинаковых меток (групп строк heatmap).
        @param labels Вектор меток строк, уже отсортированный по группам.
        @return Пара (starts, ends): начало и конец (не включая) каждой группы.
        """
        starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
        ends = np.r_[starts[1:], labels.size]
        return starts, ends


class RoomStatistics:
    """!
    @brief Число измерений и точек по помещениям (SPACEID) и порядок их вывода.
    """

    ## @brief Режимы сортировки помещений.
    SORT_MODES = ("space", "count_desc", "count_asc")

    @staticmethod
    def counts(spaces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """!
        @brief Число измерений в каждом помещении.
        @param spaces SPACEID каждого измерения этажа.
        @return Пара (номера помещений по возрастанию, число измерений).
        """
        ids, cnt = np.unique(np.asarray(spaces, dtype=np.int64), return_counts=True)
        return ids, cnt

    @staticmethod
    def point_counts(spaces: np.ndarray, x: np.ndarray, y: np.ndarray,
                     ids: np.ndarray) -> np.ndarray:
        """!
        @brief Число разных точек (пар координат) в каждом помещении.
        @param spaces SPACEID каждого измерения этажа.
        @param x LONGITUDE каждого измерения.
        @param y LATITUDE каждого измерения.
        @param ids Номера помещений (как в counts()).
        @return Вектор длины len(ids).
        """
        keys = np.column_stack([np.asarray(spaces, dtype=float), x, y])
        uniq = np.unique(keys, axis=0)
        sp, n = np.unique(uniq[:, 0].astype(np.int64), return_counts=True)
        out = np.zeros(len(ids), dtype=np.int64)
        out[np.searchsorted(ids, sp)] = n
        return out

    @staticmethod
    def point_numbers(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """!
        @brief Номер точки для каждого измерения одного помещения.
        @details Точки нумеруются с 1 в порядке первого появления пары
        координат.
        @param x LONGITUDE измерений.
        @param y LATITUDE измерений.
        @return Целочисленный вектор той же длины.
        """
        _, first, inv = np.unique(np.column_stack([x, y]), axis=0,
                                  return_index=True, return_inverse=True)
        rank = np.empty(first.size, dtype=np.int64)
        rank[np.argsort(first)] = np.arange(1, first.size + 1)
        return rank[np.asarray(inv).ravel()]

    @staticmethod
    def order(ids: np.ndarray, counts: np.ndarray, mode: str) -> np.ndarray:
        """!
        @brief Порядок вывода помещений.
        @details "space" — по номеру помещения; "count_desc" — по убыванию
        числа измерений; "count_asc" — по возрастанию. При равном числе
        измерений помещения идут по номеру.
        @param ids Номера помещений.
        @param counts Число измерений в каждом.
        @param mode Режим из SORT_MODES.
        @return Массив индексов в ids.
        """
        if mode == "count_desc":
            return np.lexsort((ids, -counts))
        if mode == "count_asc":
            return np.lexsort((ids, counts))
        return np.argsort(ids, kind="stable")


class Geometry:
    """!
    @brief Геометрические расчёты для карты точек.
    """

    @staticmethod
    def padded_bbox(x: np.ndarray, y: np.ndarray, frac: float = 0.15,
                    min_pad: float = 1.5) -> Tuple[float, float, float, float, float, float]:
        """!
        @brief Ограничивающий прямоугольник точек с отступом.
        @details Отступ по каждой оси равен max(min_pad, frac * размах), чтобы
        рамка вокруг комнаты не прилипала к точкам и не вырождалась в линию.
        @param x Координаты X (LONGITUDE), м.
        @param y Координаты Y (LATITUDE), м.
        @param frac Доля размаха, идущая на отступ.
        @param min_pad Минимальный отступ, м.
        @return (x0, x1, y0, y1, px, py): границы точек и отступы по осям.
        """
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        px = max(min_pad, (x1 - x0) * frac)
        py = max(min_pad, (y1 - y0) * frac)
        return x0, x1, y0, y1, px, py


class SvdSubspace:
    """!
    @brief Ортонормированный базис подпространства одного класса.

    @details Для матрицы класса X (Nc x D) выполняется SVD X = U S Vt.
    Строки Vt — ортонормированные векторы в пространстве признаков,
    упорядоченные по убыванию сингулярных чисел. Первые r строк дают
    наилучшее (в смысле наименьших квадратов) r-мерное подпространство,
    проходящее через ноль.
    """

    def __init__(self, basis: np.ndarray, singular_values: np.ndarray):
        """!
        @brief Создаёт объект из уже посчитанного базиса.
        @param basis Матрица (r_max x D), строки — ортонормированные векторы.
        @param singular_values Соответствующие сингулярные числа.
        """
        ## @brief Строки — базисные векторы (r_max x D).
        self.basis = basis
        ## @brief Сингулярные числа, по убыванию.
        self.singular_values = singular_values

    @classmethod
    def fit(cls, x: np.ndarray, rmax: int) -> "SvdSubspace":
        """!
        @brief Строит базис класса через экономичный SVD.
        @param x Матрица класса (Nc x D), строки уже нормированы.
        @param rmax Максимальный ранг, который понадобится. Хранится
        min(rmax, rank(Vt)) векторов.
        @return Новый SvdSubspace.
        """
        _, s, vt = svd(x, full_matrices=False)
        k = min(rmax, vt.shape[0])
        return cls(vt[:k].copy(), s[:k].copy())

    @property
    def max_rank(self) -> int:
        """!
        @brief Сколько базисных векторов сохранено.
        @return Число строк basis.
        """
        return self.basis.shape[0]

    def projection_energy(self, x: np.ndarray, r: int) -> np.ndarray:
        """!
        @brief Энергия проекции отпечатков на первые r векторов базиса.
        @details Для строки x считается ||x Vr^T||^2 = сумма квадратов
        координат в базисе. Так как базис ортонормирован, это квадрат длины
        ортогональной проекции на подпространство. Чем ближе к ||x||^2 = 1,
        тем лучше отпечаток описывается классом.
        @param x Матрица отпечатков (N x D) в том же пространстве, что базис.
        @param r Ранг подпространства (берутся первые r строк).
        @return Вектор энергий длины N.
        """
        basis = self.basis[:r]
        return np.sum((x @ basis.T) ** 2, axis=1)


class SubspaceClassifier:
    """!
    @brief Классификатор по максимуму энергии проекции на подпространства классов.

    @details Для каждого класса хранится свой SvdSubspace. Отпечаток относится
    к тому классу, на подпространство которого его проекция длиннее всего.
    В общем виде пространства признаков у классов могут быть разными,
    поэтому scores()/predict() принимают функцию, выдающую признаки для
    конкретного класса; для общего пространства есть predict_shared().
    """

    def __init__(self):
        """!
        @brief Пустой классификатор; заполняется методом fit().
        """
        ## @brief Словарь «метка класса -> SvdSubspace».
        self.subspaces: Dict[int, SvdSubspace] = {}
        ## @brief Отсортированный массив меток классов.
        self.classes = np.array([], dtype=int)

    def fit(self, class_matrices: Dict[int, np.ndarray], rmax: int) -> "SubspaceClassifier":
        """!
        @brief Строит базисы всех классов.
        @param class_matrices Словарь «метка -> матрица класса (Nc x Dc)».
        @param rmax Максимальный ранг базиса.
        @return self, чтобы можно было писать цепочкой.
        """
        self.classes = np.array(sorted(int(c) for c in class_matrices), dtype=int)
        self.subspaces = {int(c): SvdSubspace.fit(class_matrices[int(c)], rmax)
                          for c in self.classes}
        return self

    def fit_labeled(self, x: np.ndarray, y: np.ndarray, rmax: int) -> "SubspaceClassifier":
        """!
        @brief Строит базисы по общей матрице признаков и меткам.
        @details Строки каждого класса вырезаются из x.
        @param x Матрица признаков (N x D).
        @param y Метки классов длины N.
        @param rmax Максимальный ранг базиса.
        @return self.
        """
        self.classes = np.unique(y).astype(int)
        self.subspaces = {int(c): SvdSubspace.fit(x[y == c], rmax)
                          for c in self.classes}
        return self

    def basis_rank(self, c: int) -> int:
        """!
        @brief Число сохранённых векторов базиса класса c.
        @param c Метка класса.
        @return Ранг базиса.
        """
        return self.subspaces[int(c)].max_rank

    def min_rank(self) -> int:
        """!
        @brief Наибольший ранг, доступный сразу всем классам.
        @return Минимум basis_rank() по классам.
        """
        return min(s.max_rank for s in self.subspaces.values())

    def scores(self, features_for: Callable[[int], np.ndarray], r: int) -> np.ndarray:
        """!
        @brief Матрица энергий проекции «отпечаток x класс».
        @param features_for Функция, возвращающая для метки класса матрицу
        признаков отпечатков (N x Dc) в пространстве этого класса.
        @param r Ранг подпространства.
        @return Матрица (N x число классов).
        """
        cols = []
        for c in self.classes:
            cols.append(self.subspaces[int(c)].projection_energy(features_for(int(c)), r))
        return np.column_stack(cols)

    def predict(self, features_for: Callable[[int], np.ndarray], r: int) -> np.ndarray:
        """!
        @brief Распознавание: класс с максимальной энергией проекции.
        @param features_for См. scores().
        @param r Ранг подпространства.
        @return Вектор предсказанных меток длины N.
        """
        return self.classes[self.scores(features_for, r).argmax(axis=1)]

    def predict_shared(self, x: np.ndarray, r: int) -> np.ndarray:
        """!
        @brief Распознавание, когда у всех классов общее пространство признаков.
        @param x Матрица признаков (N x D).
        @param r Ранг подпространства.
        @return Вектор предсказанных меток.
        """
        return self.predict(lambda _c: x, r)


class FisherCriterion:
    """!
    @brief Критерий Фишера для отбора точек доступа (столбцов WAP).

    @details Для признака j с общим средним m_j, средним в классе m_cj,
    дисперсией в классе s2_cj и размером класса n_c:

        межклассовый разброс  B_j = sum_c n_c (m_cj - m_j)^2
        внутриклассовый       W_j = sum_c n_c s2_cj
        оценка Фишера         F_j = B_j / W_j

    Большое F_j означает, что признак сильно меняется между классами и слабо
    внутри класса, то есть хорошо их разделяет. Считается только по
    обучающей выборке.
    """

    ## @brief Защита от деления на ноль для постоянных признаков.
    EPS = 1e-12

    @staticmethod
    def scatter_per_feature(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """!
        @brief Межклассовый и внутриклассовый разброс каждого признака.
        @param x Матрица признаков (N x D).
        @param y Метки классов длины N.
        @return Пара векторов (B, W) длины D.
        """
        mu = x.mean(axis=0)
        between = np.zeros(x.shape[1])
        within = np.zeros(x.shape[1])
        for c in np.unique(y):
            xc = x[y == c]
            mc = xc.mean(axis=0)
            between += len(xc) * (mc - mu) ** 2
            within += ((xc - mc) ** 2).sum(axis=0)
        return between, within

    @classmethod
    def feature_scores(cls, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """!
        @brief Оценка Фишера F_j = B_j / W_j для каждого признака.
        @details Признак, постоянный во всей выборке (например, WAP, который
        нигде не виден), получает 0.
        @param x Матрица признаков (N x D).
        @param y Метки классов.
        @return Вектор оценок длины D.
        """
        between, within = cls.scatter_per_feature(x, y)
        return between / (within + cls.EPS)

    @staticmethod
    def select_columns(scores: np.ndarray, m: int) -> np.ndarray:
        """!
        @brief Индексы m признаков с наибольшей оценкой Фишера.
        @details Столбцы сортируются по убыванию оценки, берутся первые m, затем индексы
        упорядочиваются по возрастанию. Набор фиксирован и одинаков для всех
        измерений и классов, то есть R^520 -> R^m — линейная проекция.
        @param scores Вектор оценок (см. feature_scores()).
        @param m Сколько признаков оставить.
        @return Отсортированный массив индексов длины min(m, D).
        """
        order = np.argsort(scores)[::-1][:m]
        return np.sort(order)


class PrototypeClassifier:
    """!
    @brief Классификатор по эталонам классов и скалярному произведению.

    @details Эталон класса c — среднее арифметическое его векторов:

        p_c = (x_1 + x_2 + ... + x_Nc) / Nc

    Отпечаток x относится к классу с наибольшим скалярным произведением
    <x, p_c> = sum_j x_j * p_cj. Если векторы нормированы по энергии
    (||x|| = 1), то <x, p_c> = ||p_c|| * cos(x, p_c): учитывается и угол
    между отпечатком и эталоном, и длина эталона. Длина эталона тем меньше,
    чем сильнее разбросаны векторы класса, поэтому при normalize=True эталоны
    дополнительно приводятся к единичной длине, и сравнение идёт чисто по
    косинусу угла.
    """

    def __init__(self, normalize: bool = False):
        """!
        @brief Создаёт пустой классификатор.
        @param normalize Приводить ли эталоны к единичной длине (косинус).
        """
        ## @brief Нормировать ли эталоны.
        self.normalize = normalize
        ## @brief Отсортированные метки классов.
        self.classes = np.array([], dtype=int)
        ## @brief Матрица эталонов (число классов x D), строка — эталон класса.
        self.prototypes = np.zeros((0, 0))
        ## @brief Число обучающих векторов каждого класса.
        self.counts = np.array([], dtype=int)

    @staticmethod
    def class_mean(x: np.ndarray) -> np.ndarray:
        """!
        @brief Эталон: сумма векторов, делённая на их количество.
        @param x Матрица векторов одного класса (Nc x D).
        @return Вектор длины D; для пустой матрицы — нули.
        """
        if x.shape[0] == 0:
            return np.zeros(x.shape[1])
        return x.sum(axis=0) / x.shape[0]

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PrototypeClassifier":
        """!
        @brief Считает эталоны всех классов.
        @param x Матрица признаков (N x D).
        @param y Метки классов длины N.
        @return self.
        """
        self.classes = np.unique(y).astype(int)
        self.prototypes = np.vstack([self.class_mean(x[y == c]) for c in self.classes])
        self.counts = np.array([int((y == c).sum()) for c in self.classes])
        if self.normalize:
            self.prototypes = RssiMath.normalize_energy(self.prototypes)
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        """!
        @brief Скалярные произведения каждого отпечатка с каждым эталоном.
        @param x Матрица отпечатков (N x D) в том же пространстве, что эталоны.
        @return Матрица (N x число классов): элемент [i, k] = <x_i, p_k>.
        """
        return x @ self.prototypes.T

    def predict(self, x: np.ndarray) -> np.ndarray:
        """!
        @brief Класс с максимальным скалярным произведением.
        @param x Матрица отпечатков (N x D).
        @return Вектор предсказанных меток длины N.
        """
        return self.classes[self.scores(x).argmax(axis=1)]


class ClassificationMetrics:
    """!
    @brief Метрики качества для меток вида BUILDINGID * 10 + FLOOR.
    """

    @staticmethod
    def accuracy(pred: np.ndarray, true: np.ndarray) -> float:
        """!
        @brief Доля полностью верных ответов (здание и этаж).
        @param pred Предсказанные метки.
        @param true Истинные метки.
        @return Доля в [0, 1].
        """
        return float((pred == true).mean())

    @staticmethod
    def building_accuracy(pred: np.ndarray, true: np.ndarray) -> float:
        """!
        @brief Доля верно угаданных зданий (метка // 10).
        @param pred Предсказанные метки.
        @param true Истинные метки.
        @return Доля в [0, 1].
        """
        return float((pred // 10 == true // 10).mean())

    @staticmethod
    def floor_accuracy(pred: np.ndarray, true: np.ndarray) -> float:
        """!
        @brief Доля верно угаданных этажей (метка % 10), здание не учитывается.
        @param pred Предсказанные метки.
        @param true Истинные метки.
        @return Доля в [0, 1].
        """
        return float((pred % 10 == true % 10).mean())

    @classmethod
    def all(cls, pred: np.ndarray, true: np.ndarray) -> Tuple[float, float, float]:
        """!
        @brief Все три метрики сразу.
        @param pred Предсказанные метки.
        @param true Истинные метки.
        @return (accuracy, building, floor).
        """
        return (cls.accuracy(pred, true), cls.building_accuracy(pred, true),
                cls.floor_accuracy(pred, true))


    @staticmethod
    def online_mac(m: int, r: int, n_classes: int) -> int:
        """!
        @brief Теоретическое число умножений на распознавание одного отпечатка.
        @details Выборка столбцов — индексация (бесплатно), нормирование
        ~2M, проекция на базисы всех классов n_classes * r * M.
        @param m Размерность пространства признаков.
        @param r Ранг базиса.
        @param n_classes Число классов.
        @return n_classes * r * m + 2 * m.
        """
        return n_classes * r * m + 2 * m

    @staticmethod
    def per_class_accuracy(pred: np.ndarray, true: np.ndarray,
                           classes: np.ndarray) -> np.ndarray:
        """!
        @brief Точность отдельно для каждого класса (доля его отпечатков,
        распознанных верно).
        @param pred Предсказанные метки.
        @param true Истинные метки.
        @param classes Метки классов, для которых считать.
        @return Вектор длины len(classes); NaN, если отпечатков класса нет.
        """
        out = np.full(len(classes), np.nan)
        for k, c in enumerate(classes):
            m = true == c
            if m.any():
                out[k] = float((pred[m] == c).mean())
        return out


# =========================================================================
#  Параллельное распознавание: все классы сразу, CPU (numpy) и GPU (PyTorch)
# =========================================================================

class StackedSubspaces:
    """!
    @brief Базисы всех классов, сложенные в один трёхмерный массив.

    @details Последовательный классификатор хранит 13 отдельных матриц
    B_c (r x M) и проецирует на них отпечаток по очереди. Здесь они
    складываются в один массив T (C x r x M), а из него — в одну «широкую»
    матрицу W = [B_1; B_2; …; B_C]^T размером M x (C*r). Тогда проекции
    отпечатка на все подпространства всех классов — это одно умножение
    x W: каждый столбец W — один базисный вектор какого-то класса, и все
    C*r скалярных произведений независимы друг от друга, т. е. могут
    считаться одновременно.

    Если у класса базисных векторов меньше r, недостающие строки заполняются
    нулями: нулевой вектор даёт нулевую координату и не меняет энергию.
    """

    def __init__(self, classifier: "SubspaceClassifier", r: int):
        """!
        @brief Складывает первые r векторов базиса каждого класса.
        @param classifier Обученный SubspaceClassifier.
        @param r Ранг (сколько векторов взять у каждого класса).
        """
        ## @brief Метки классов (порядок по первой оси tensor).
        self.classes = np.asarray(classifier.classes, dtype=int)
        ## @brief Ранг.
        self.r = int(r)
        first = classifier.subspaces[int(self.classes[0])].basis
        ## @brief Базисы (C x r x M), лишние строки — нули.
        self.tensor = np.zeros((len(self.classes), self.r, first.shape[1]), dtype=first.dtype)
        for k, c in enumerate(self.classes):
            b = classifier.subspaces[int(c)].basis[:self.r]
            self.tensor[k, :b.shape[0]] = b

    @property
    def n_classes(self) -> int:
        """!
        @brief Число классов C.
        @return C.
        """
        return self.tensor.shape[0]

    @property
    def dim(self) -> int:
        """!
        @brief Размерность пространства признаков M.
        @return M.
        """
        return self.tensor.shape[2]

    def weight(self) -> np.ndarray:
        """!
        @brief Широкая матрица W (M x C*r): столбец k*r + j — j-й вектор класса k.
        @return Новый непрерывный массив.
        """
        return np.ascontiguousarray(self.tensor.reshape(-1, self.dim).T)


class ProjectionKernels:
    """!
    @brief Энергии проекции на все классы: эталонные реализации на numpy (CPU).

    @details Обе функции возвращают матрицу E (N x C), E[i, k] = ||B_k x_i||^2.
    - sequential() — цикл по классам, на каждом шаге
      умножение X B_k^T, квадрат, сумма по r;
    - batched() — одно умножение X W на все классы сразу, затем квадрат и
      сумма по группам из r столбцов.
    Результаты совпадают с точностью до округления.
    """

    @staticmethod
    def sequential(x: np.ndarray, stacked: StackedSubspaces) -> np.ndarray:
        """!
        @brief Последовательно по классам (13 умножений матрицы на матрицу).
        @param x Нормированные отпечатки (N x M).
        @param stacked Сложенные базисы.
        @return Энергии (N x C).
        """
        cols = [np.sum((x @ stacked.tensor[k].T) ** 2, axis=1)
                for k in range(stacked.n_classes)]
        return np.column_stack(cols)

    @staticmethod
    def batched(x: np.ndarray, weight: np.ndarray, n_classes: int, r: int) -> np.ndarray:
        """!
        @brief Все классы одним умножением X W (M x C*r).
        @param x Нормированные отпечатки (N x M).
        @param weight Матрица StackedSubspaces.weight().
        @param n_classes Число классов C.
        @param r Ранг.
        @return Энергии (N x C).
        """
        coords = x @ weight                                  # N x C*r
        return (coords * coords).reshape(x.shape[0], n_classes, r).sum(axis=2)


class ProjectionCost:
    """!
    @brief Число операций и число шагов распознавания одного отпечатка.

    @details Онлайн-путь: нормирование x (M квадратов, M-1 сложений, корень,
    M делений) -> C*r скалярных произведений длины M (по M умножений и M-1
    сложений) -> C*r квадратов координат и C*(r-1) сложений (энергии) ->
    C-1 сравнений (выбор максимума).

    Считаются три величины:
    - work — сколько всего арифметических операций; столько шагов делает
      один последовательный вычислитель;
    - depth_by_class — длина критического пути, если каждая проекция
      считается параллельно (умножения сразу, сумма деревом за ceil(log2 M)
      шагов), но классы обрабатываются по очереди — так работает цикл по
      классам на GPU;
    - depth — длина критического пути при полном параллелизме: все C*r*M
      умножений за один шаг, все суммы деревом. Это нижняя граница числа
      шагов для любого числа ядер.
    По теореме Брента время на P ядрах не больше work / P + depth шагов.
    """

    @staticmethod
    def _log2(n: int) -> int:
        """!
        @brief Число уровней дерева при суммировании n слагаемых.
        @param n Число слагаемых (>= 1).
        @return ceil(log2 n).
        """
        return int(np.ceil(np.log2(max(1, n))))

    @classmethod
    def work(cls, m: int, r: int, n_classes: int) -> int:
        """!
        @brief Всего арифметических операций на один отпечаток.
        @param m Размерность M.
        @param r Ранг.
        @param n_classes Число классов C.
        @return Сумма операций нормирования, проекций, энергий и сравнений.
        """
        norm = m + (m - 1) + 1 + m
        proj = n_classes * r * (2 * m - 1)
        energy = n_classes * r + n_classes * (r - 1)
        return norm + proj + energy + (n_classes - 1)

    @classmethod
    def multiplications(cls, m: int, r: int, n_classes: int) -> int:
        """!
        @brief Умножений (и делений) на один отпечаток.
        @param m Размерность M.
        @param r Ранг.
        @param n_classes Число классов C.
        @return 2M + C*r*M + C*r.
        """
        return 2 * m + n_classes * r * m + n_classes * r

    @classmethod
    def _norm_depth(cls, m: int) -> int:
        """!
        @brief Шагов нормирования при параллельном счёте.
        @param m Размерность M.
        @return Квадраты (1) + сумма деревом + корень (1) + деление (1).
        """
        return 1 + cls._log2(m) + 1 + 1

    @classmethod
    def _class_depth(cls, m: int, r: int) -> int:
        """!
        @brief Шагов на один класс, когда все его r проекций идут параллельно.
        @param m Размерность M.
        @param r Ранг.
        @return Умножение (1) + сумма по M + квадрат (1) + сумма по r.
        """
        return 1 + cls._log2(m) + 1 + cls._log2(r)

    @classmethod
    def depth_by_class(cls, m: int, r: int, n_classes: int) -> int:
        """!
        @brief Критический путь, когда классы считаются по очереди.
        @param m Размерность M.
        @param r Ранг.
        @param n_classes Число классов C.
        @return Шагов на отпечаток (сравнения максимума идут по ходу цикла).
        """
        return cls._norm_depth(m) + n_classes * cls._class_depth(m, r) + (n_classes - 1)

    @classmethod
    def depth(cls, m: int, r: int, n_classes: int) -> int:
        """!
        @brief Критический путь при полном параллелизме по классам и координатам.
        @param m Размерность M.
        @param r Ранг.
        @param n_classes Число классов C.
        @return Шагов на отпечаток; от числа отпечатков не зависит.
        """
        return cls._norm_depth(m) + cls._class_depth(m, r) + cls._log2(n_classes)


class TorchDevice:
    """!
    @brief Вычислительное устройство PyTorch: выбор, синхронизация, пересылка.

    @details PyTorch подключается только здесь и только если установлен.
    Устройство выбирается так: "auto" — CUDA (видеокарта NVIDIA), иначе
    Apple MPS (видеоядро Mac на M1/M2/M3…), иначе CPU. Вызовы ядер на GPU
    асинхронны: функция возвращается сразу, а считает видеокарта потом.
    Поэтому перед засечкой и после неё вызывается synchronize() — она ждёт,
    пока видеокарта закончит всё, что ей поручено.
    """

    def __init__(self, preferred: str = "auto"):
        """!
        @brief Подключает PyTorch и выбирает устройство.
        @param preferred "auto", "cuda", "mps" или "cpu".
        @exception ImportError Если PyTorch не установлен.
        @exception RuntimeError Если запрошенного устройства нет.
        """
        import torch                                    # необязательная зависимость
        ## @brief Модуль torch.
        self.torch = torch
        cuda = torch.cuda.is_available()
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        kind = preferred
        if kind == "auto":
            kind = "cuda" if cuda else "mps" if mps else "cpu"
        if (kind == "cuda" and not cuda) or (kind == "mps" and not mps):
            raise RuntimeError(f"Устройство {kind} недоступно")
        ## @brief Объект torch.device.
        self.device = torch.device(kind)
        ## @brief Вид устройства: "cuda", "mps" или "cpu".
        self.kind = kind
        ## @brief Тип чисел: на MPS нет float64, поэтому везде float32.
        self.dtype = torch.float32

    @staticmethod
    def available() -> bool:
        """!
        @brief Установлен ли PyTorch.
        @return True, если import torch проходит.
        """
        try:
            import torch                                # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def is_gpu(self) -> bool:
        """!
        @brief Видеокарта это или процессор.
        @return True для CUDA и MPS.
        """
        return self.kind != "cpu"

    @property
    def name(self) -> str:
        """!
        @brief Понятное имя устройства для отчёта.
        @return Например "CUDA: NVIDIA GeForce RTX 3060" или "MPS: Apple GPU".
        """
        t = self.torch
        if self.kind == "cuda":
            return f"CUDA: {t.cuda.get_device_name(self.device)}"
        if self.kind == "mps":
            return "MPS: видеоядро Apple"
        return f"CPU ({t.get_num_threads()} потоков PyTorch)"

    @property
    def short(self) -> str:
        """!
        @brief Короткое имя для подписей: "CUDA", "MPS" или "torch-CPU".
        @return Строка.
        """
        return {"cuda": "CUDA", "mps": "MPS"}.get(self.kind, "torch-CPU")

    def synchronize(self) -> None:
        """!
        @brief Ждёт завершения всех поставленных на устройство вычислений.
        """
        if self.kind == "cuda":
            self.torch.cuda.synchronize(self.device)
        elif self.kind == "mps":
            self.torch.mps.synchronize()

    def upload(self, a: np.ndarray, dtype=None):
        """!
        @brief Копирует массив numpy на устройство.
        @param a Массив.
        @details Тип приводится ещё на хосте: на Apple MPS тензоров float64
        не бывает, поэтому на устройство уходит уже float32.
        @param dtype Тип torch (по умолчанию self.dtype).
        @return Тензор на устройстве.
        """
        t = self.torch.from_numpy(np.ascontiguousarray(a)).to(dtype=dtype or self.dtype)
        return t.to(device=self.device)


class TorchProjector:
    """!
    @brief Распознавание «максимум энергии проекции» на устройстве PyTorch.

    @details Базисы и номера отобранных столбцов один раз копируются на
    устройство в конструкторе. Отпечатки копируются отдельно (upload()).
    Методы energies_*() и recognize() работают только с данными, которые уже
    лежат на устройстве, поэтому их время — чистое время счёта без пересылки.

    Три способа посчитать энергии (результат одинаковый):
    - "classes" — цикл по 13 классам, на каждом шаге умножение Z B_k^T на
      видеокарте; классы идут по очереди, параллельно только внутри класса;
    - "gemm" — одно умножение Z W (N x M на M x C*r), квадрат, сумма по
      группам r: все отпечатки, классы и координаты сразу; умножение делает
      библиотека (cuBLAS / Metal Performance Shaders) блоками с общей памятью;
    - "naive" — буквально «умножить вектор на матрицу и просуммировать»:
      все произведения z_i[m] * B_k[j, m] создаются как отдельный массив
      (N x C x r x M) и суммируются по M, частями, чтобы уместиться в память.
    """

    ## @brief Способы счёта и их подписи.
    MODES = {"classes": "по классам", "gemm": "один GEMM", "naive": "поэлементно"}

    ## @brief Предел элементов промежуточного массива способа "naive" (64 Мб float32).
    NAIVE_CHUNK_ELEMENTS = 16 * 1024 * 1024

    def __init__(self, device: TorchDevice, stacked: StackedSubspaces, columns: np.ndarray):
        """!
        @brief Копирует базисы и столбцы на устройство.
        @param device Устройство.
        @param stacked Сложенные базисы (C x r x M).
        @param columns Номера отобранных WAP (длина M).
        """
        ## @brief Устройство.
        self.dev = device
        ## @brief Число классов C.
        self.n_classes = stacked.n_classes
        ## @brief Ранг r.
        self.r = stacked.r
        ## @brief Базисы на устройстве (C x r x M).
        self.bases = device.upload(stacked.tensor)
        ## @brief Широкая матрица на устройстве (M x C*r).
        self.weight = device.upload(stacked.weight())
        ## @brief Номера столбцов на устройстве.
        self.columns = device.upload(np.asarray(columns), dtype=device.torch.long)

    def upload(self, x_scaled: np.ndarray):
        """!
        @brief Копирует отпечатки ([0, 1], все 520 WAP) на устройство.
        @param x_scaled Матрица (N x 520).
        @return Тензор на устройстве.
        """
        return self.dev.upload(x_scaled)

    def normalize(self, xd):
        """!
        @brief Выборка M столбцов и нормирование строк до длины 1 на устройстве.
        @details Нулевые строки остаются нулевыми, как в RssiMath.normalize_energy().
        @param xd Отпечатки на устройстве (N x 520).
        @return Тензор (N x M).
        """
        t = self.dev.torch
        z = xd.index_select(1, self.columns)
        n = t.linalg.vector_norm(z, dim=1, keepdim=True)
        return z / t.where(n == 0, t.ones_like(n), n)

    def energies_classes(self, z):
        """!
        @brief Энергии: классы по очереди (C умножений матриц).
        @param z Нормированные отпечатки на устройстве (N x M).
        @return Тензор (N x C).
        """
        t = self.dev.torch
        return t.stack([(z @ self.bases[k].T).square().sum(dim=1)
                        for k in range(self.n_classes)], dim=1)

    def energies_gemm(self, z):
        """!
        @brief Энергии: одно умножение на широкую матрицу W.
        @param z Нормированные отпечатки на устройстве (N x M).
        @return Тензор (N x C).
        """
        return (z @ self.weight).square().view(z.shape[0], self.n_classes, self.r).sum(dim=2)

    def energies_naive(self, z):
        """!
        @brief Энергии: явные произведения z[m] * B[j, m] и сумма по m.
        @details Промежуточный массив (n x C x r x M) строится для блоков по n
        отпечатков так, чтобы в нём было не больше NAIVE_CHUNK_ELEMENTS чисел.
        @param z Нормированные отпечатки на устройстве (N x M).
        @return Тензор (N x C).
        """
        t = self.dev.torch
        per_row = self.n_classes * self.r * z.shape[1]
        step = max(1, self.NAIVE_CHUNK_ELEMENTS // per_row)
        parts = []
        for i in range(0, z.shape[0], step):
            prod = z[i:i + step, None, None, :] * self.bases[None]     # n x C x r x M
            parts.append(prod.sum(dim=3).square().sum(dim=2))
        return t.cat(parts, dim=0)

    def energies(self, z, mode: str):
        """!
        @brief Энергии выбранным способом.
        @param z Нормированные отпечатки на устройстве.
        @param mode Ключ MODES.
        @return Тензор (N x C).
        """
        return {"classes": self.energies_classes, "gemm": self.energies_gemm,
                "naive": self.energies_naive}[mode](z)

    def recognize(self, xd, mode: str = "gemm", normalize: bool = True):
        """!
        @brief Онлайн-распознавание на устройстве: столбцы -> нормирование ->
        энергии -> номер класса с максимумом.
        @details Нормирование на ответ не влияет: у x / ||x|| энергия по
        каждому классу делится на одно и то же ||x||^2, и максимум остаётся
        у того же класса. Поэтому normalize=False даёт те же ответы на
        меньшем числе операций (нулевой отпечаток в обоих случаях даёт
        нули и класс с индексом 0).
        @param xd Отпечатки на устройстве (N x 520).
        @param mode Способ счёта энергий.
        @param normalize Нормировать ли строки (False — только выборка столбцов).
        @return Тензор индексов классов (N) на устройстве; метки — classes[индекс].
        """
        z = self.normalize(xd) if normalize else xd.index_select(1, self.columns)
        return self.energies(z, mode).argmax(dim=1)

    def download(self, idx) -> np.ndarray:
        """!
        @brief Копирует результат на хост.
        @param idx Тензор индексов на устройстве.
        @return Массив numpy.
        """
        return idx.cpu().numpy()

    def kernel_launches(self, mode: str, n: int, m: int, normalize: bool = True) -> int:
        """!
        @brief Сколько операций (запусков ядер) ставит на устройство recognize().
        @details Подсчёт по коду выше: нормирование — 6 операций (выборка
        столбцов, норма, сравнение с нулём, единицы, выбор, деление), выбор
        максимума — 1; энергии: "classes" — 3 на класс (умножение, квадрат,
        сумма) и склейка, "gemm" — 3, "naive" — 4 на блок и склейка.
        Представления (view, .T) ядер не запускают.
        @param mode Способ счёта энергий.
        @param n Число отпечатков в вызове.
        @param m Размерность M.
        @param normalize Нормирование включено (иначе — 1 операция выборки столбцов).
        @return Число операций.
        """
        if mode == "classes":
            core = 3 * self.n_classes + 1
        elif mode == "gemm":
            core = 3
        else:
            step = max(1, self.NAIVE_CHUNK_ELEMENTS // (self.n_classes * self.r * m))
            core = 4 * int(np.ceil(n / step)) + 1
        return (6 if normalize else 1) + core + 1
