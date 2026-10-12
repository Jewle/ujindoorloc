# -*- coding: utf-8 -*-
"""!
@file math_core.py
@brief Математическое ядро: все вычисления программы собраны здесь.

@details Модуль не знает ни про Tkinter, ни про matplotlib, ни про pandas.
Он работает только с массивами numpy, поэтому его можно тестировать и
переиспользовать отдельно от интерфейса. Классы ядра:

- RssiMath — операции над сырыми RSSI: маска обнаружения, перевод в [0, 1],
  нормирование по энергии, compact-упаковка «только обнаруженные + нули»;
- RssiStatistics — статистики для тепловых карт: доля обнаружения WAP,
  средний RSSI по обнаружениям, порядок столбцов;
- Geometry — геометрия рамки выделенной комнаты;
- SvdSubspace — ортонормированный базис одного класса через SVD и энергия
  проекции на него;
- SubspaceClassifier — классификатор «ближайшее подпространство» по набору
  базисов классов;
- FisherCriterion — критерий Фишера: оценка каждого признака и отношение
  следов межклассового и внутриклассового разброса;
- PrototypeClassifier — эталон класса (среднее его векторов) и
  распознавание по скалярному произведению с эталонами;
- ClassificationMetrics — точность по классу, зданию и этажу;
- GroupSplitter — разбиение групп (пользователей) на фолды.
"""

import warnings
from typing import Callable, Dict, Iterable, List, Tuple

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
        @details Шаги, как в preprocess() исходного SVD-скрипта:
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
    def compact_rows(rssi: np.ndarray, width: int, not_detected: int,
                     rssi_floor: float) -> np.ndarray:
        """!
        @brief Compact-упаковка: только обнаруженные RSSI, дополненные нулями.
        @details Для каждой строки:
          1. берутся только значения != not_detected в исходном порядке WAP;
          2. если их больше width, лишние справа отбрасываются;
          3. значения переводятся в [0, 1] (to_unit_range);
          4. строка дополняется нулями справа до длины width.
        Номер WAP при этом намеренно теряется — это ровно схема
        «полезные RSSI + нулевое дополнение» из исходного скрипта.
        Энергетическое нормирование здесь не делается.
        @param rssi Матрица сырых RSSI (точки x 520).
        @param width Длина результата (Mmax класса).
        @param not_detected Значение «не обнаружен».
        @param rssi_floor Нижняя граница RSSI, дБм.
        @return Матрица (точки x width) со значениями в [0, 1].
        """
        out = np.zeros((len(rssi), width), dtype=np.float64)
        if width == 0:
            return out
        for i, row in enumerate(rssi):
            values = row[row != not_detected]
            if values.size:
                values = values[:width]
                out[i, :values.size] = RssiMath.to_unit_range(
                    values.reshape(1, -1), not_detected, rssi_floor)[0]
        return out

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
        @details Это полоска над тепловой картой. Значение 1 означает, что WAP
        виден во всех точках класса; меньше 1 — что в части точек сигнал не
        пойман (WAP далеко, за стеной, или телефон его пропустил).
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
    Пространства признаков у классов могут быть разными (compact-вариант),
    поэтому при распознавании передаётся функция, выдающая признаки для
    конкретного класса.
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
        @details Эквивалент fit_class_svd_full() исходного скрипта: строки
        каждого класса вырезаются из x прямо здесь.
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
    @brief Критерий Фишера для отбора признаков и оценки разделимости классов.

    @details Для признака j с общим средним m_j, средним в классе m_cj,
    дисперсией в классе s2_cj и размером класса n_c:

        межклассовый разброс  B_j = sum_c n_c (m_cj - m_j)^2
        внутриклассовый       W_j = sum_c n_c s2_cj
        оценка Фишера         F_j = B_j / W_j

    Большое F_j означает, что признак сильно меняется между классами и слабо
    внутри класса, то есть хорошо их разделяет. Суммы B_j и W_j по всем
    признакам — это следы матриц межклассового (Sb) и внутриклассового (Sw)
    разброса; их отношение tr(Sb)/tr(Sw) — скалярный критерий разделимости
    всего пространства.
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
        return between / np.maximum(within, cls.EPS)

    @staticmethod
    def top_features(scores: np.ndarray, k: int) -> np.ndarray:
        """!
        @brief Индексы k признаков с наибольшей оценкой Фишера.
        @details Сортировка устойчивая, поэтому при равных оценках выигрывает
        меньший номер WAP. Результат возвращается в порядке убывания оценки.
        @param scores Вектор оценок (см. feature_scores()).
        @param k Сколько признаков оставить (обрезается до len(scores)).
        @return Массив индексов длины min(k, D).
        """
        order = np.argsort(-scores, kind="stable")
        return order[:min(k, scores.size)]

    @classmethod
    def trace_ratio(cls, x: np.ndarray, y: np.ndarray) -> float:
        """!
        @brief Скалярный критерий разделимости J = tr(Sb) / tr(Sw).
        @param x Матрица признаков (N x D).
        @param y Метки классов.
        @return Значение J (больше — классы разделены лучше).
        """
        between, within = cls.scatter_per_feature(x, y)
        return float(between.sum() / max(within.sum(), cls.EPS))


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


class GroupSplitter:
    """!
    @brief Разбиение групп (например, USERID) на фолды для проверки обобщения.
    """

    @staticmethod
    def folds(groups: np.ndarray, n_folds: int,
              rng: np.random.Generator) -> List[np.ndarray]:
        """!
        @brief Случайно делит уникальные группы на n_folds почти равных частей.
        @details Повторяет исходный скрипт: np.array_split(rng.permutation(uid)).
        Каждый вызов сдвигает состояние rng, поэтому порядок вызовов важен для
        воспроизводимости.
        @param groups Вектор групп для всех строк.
        @param n_folds Число фолдов.
        @param rng Генератор случайных чисел numpy.
        @return Список массивов групп, отложенных в каждом фолде.
        """
        uid = np.unique(groups)
        return np.array_split(rng.permutation(uid), n_folds)

    @staticmethod
    def holdout_mask(groups: np.ndarray, hold: Iterable) -> np.ndarray:
        """!
        @brief Маска строк, чья группа отложена в фолде.
        @param groups Вектор групп для всех строк.
        @param hold Группы текущего фолда.
        @return Булева маска длины len(groups).
        """
        return np.isin(groups, hold)
