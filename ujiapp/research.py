# -*- coding: utf-8 -*-
"""!
@file research.py
@brief Библиотека исследования редукции данных: SVD-подпространства разного
размера, compact-представление, отбор WAP по критерию Фишера.

@details Логика перенесена из svd_ujiindoorloc_full_vs_compact_2.py без
изменения результатов (те же ранги, те же формулы, тот же порядок вызовов
генератора случайных чисел), и дополнена исследованием по Фишеру.

Основные классы:
- ExperimentConfig — параметры эксперимента;
- Representation и наследники FullRepresentation, CompactRepresentation,
  FisherRepresentation — способы превратить сырые RSSI в признаки и обучить
  на них SVD-классификатор;
- RankStudy — прогон одного представления по всем рангам;
- UserGroupCheck — проверка обобщения по USERID;
- FisherStudy — сетка «K лучших WAP по Фишеру x ранг»;
- PrototypeStudy — эталоны классов (средние векторы) и распознавание по
  скалярному произведению отпечатка с эталоном;
- ReportFormatter — текст отчёта в том же формате, что печатал скрипт;
- ExperimentRunner — весь эксперимент целиком, результат — ExperimentReport.

Все формулы (SVD, проекции, оценки Фишера, метрики) — в math_core.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import config
from .data import RssiNormalizer, UjiDataset
from .math_core import (ClassificationMetrics, FisherCriterion, GroupSplitter,
                        PrototypeClassifier, RssiMath, SubspaceClassifier)

## @brief Тип функции вывода строки отчёта.
LogFn = Callable[[str], None]


@dataclass
class ExperimentConfig:
    """!
    @brief Параметры исследования.
    """
    ## @brief Ранги SVD (размеры подпространств).
    ranks: List[int] = field(default_factory=lambda: list(config.RANKS))
    ## @brief Размеры K подмножеств WAP по критерию Фишера.
    fisher_sizes: List[int] = field(default_factory=lambda: list(config.FISHER_SIZES))
    ## @brief Выполнять ли проверку обобщения по USERID.
    group_check: bool = True
    ## @brief Выполнять ли исследование по Фишеру.
    fisher: bool = True
    ## @brief Выполнять ли исследование эталонов (скалярное произведение).
    prototypes: bool = True
    ## @brief Зерно генератора для фолдов USERID.
    seed: int = config.RESEARCH_SEED
    ## @brief Число фолдов USERID.
    folds: int = config.GROUP_FOLDS
    ## @brief Ширина поля «rank=…» в строках точности (68 — как в исходном
    ## скрипте; окно исследования ставит меньше, чтобы строка помещалась).
    name_width: int = 68


@dataclass
class RankResult:
    """!
    @brief Результат одного представления при одном ранге (строка сводной таблицы).
    """
    ## @brief Имя представления: "full-520", "compact", "fisher-K".
    representation: str
    ## @brief Ранг подпространства.
    rank: int
    ## @brief Время обучения всех SVD, с.
    train_time: float
    ## @brief Время распознавания всей валидации, с.
    recognition_time: float
    ## @brief Доля верных классов.
    accuracy: float
    ## @brief Доля верных зданий.
    building: float
    ## @brief Доля верных этажей.
    floor: float

    def __getitem__(self, key):
        """!
        @brief Доступ как к словарю (row["accuracy"]), как в исходном скрипте.
        @param key Имя поля.
        @return Значение поля.
        """
        return getattr(self, key)


@dataclass
class GroupCheckResult:
    """!
    @brief Результат проверки обобщения по USERID для одного представления.
    """
    ## @brief Имя представления.
    representation: str
    ## @brief Ранг, при котором проверяли.
    rank: int
    ## @brief Отложенные пользователи каждого фолда.
    holdouts: List[List[int]]
    ## @brief Точность на каждом фолде.
    accuracies: List[float]

    @property
    def mean(self) -> float:
        """!
        @brief Средняя точность по фолдам.
        @return Среднее accuracies.
        """
        return float(np.mean(self.accuracies))


class Representation:
    """!
    @brief Базовый класс: способ получить признаки и обучить SVD-классификатор.

    @details Жизненный цикл:
      1. prepare_train(raw, y) — подготовка обучающих признаков (время
         возвращается и печатается отдельно);
      2. fit(rmax) — SVD по классам, возвращает время обучения;
      3. prepare_queries(raw) — подготовка отпечатков, которую не нужно
         включать во время распознавания (например, нормализация full);
      4. predict(r) — распознавание подготовленных отпечатков с рангом r;
      5. usable_ranks(ranks) — какие ранги имеет смысл перебирать.
    """

    ## @brief Короткое имя для таблиц.
    name = "base"
    ## @brief Подпись для графиков.
    label = ""

    def __init__(self, normalizer: RssiNormalizer):
        """!
        @brief Создаёт представление.
        @param normalizer Нормализатор RSSI.
        """
        ## @brief Нормализатор RSSI.
        self.norm = normalizer
        ## @brief Обученный классификатор.
        self.classifier = SubspaceClassifier()

    def prepare_train(self, raw: np.ndarray, y: np.ndarray) -> float:
        """!
        @brief Подготовка обучающих признаков.
        @param raw Сырые RSSI train (N x 520).
        @param y Метки классов.
        @return Время подготовки, с.
        """
        raise NotImplementedError

    def fit(self, rmax: int) -> float:
        """!
        @brief Обучение SVD-базисов классов.
        @param rmax Максимальный ранг.
        @return Время обучения, с.
        """
        raise NotImplementedError

    def prepare_queries(self, raw: np.ndarray) -> None:
        """!
        @brief Подготовка отпечатков для распознавания (вне замера времени).
        @param raw Сырые RSSI (N x 520).
        """
        raise NotImplementedError

    def predict(self, r: int) -> np.ndarray:
        """!
        @brief Распознавание подготовленных отпечатков.
        @param r Ранг.
        @return Предсказанные метки.
        """
        raise NotImplementedError

    def usable_ranks(self, ranks: Sequence[int]) -> List[int]:
        """!
        @brief Ранги, не превышающие размер базисов всех классов.
        @param ranks Запрошенные ранги.
        @return Отфильтрованный список.
        """
        return [r for r in ranks if r <= self.classifier.min_rank()]


class FullRepresentation(Representation):
    """!
    @brief Полный вектор: 520 WAP -> [0, 1] -> единичная энергия.
    """

    name = "full-520"
    label = "Полные данные (520 признаков)"

    def __init__(self, normalizer: RssiNormalizer):
        """!
        @brief Создаёт полное представление.
        @param normalizer Нормализатор RSSI.
        """
        super().__init__(normalizer)
        self.x_train = None
        self.y_train = None
        self.x_query = None

    def prepare_train(self, raw, y):
        """!
        @brief Нормализует train (см. RssiNormalizer.full()).
        @param raw Сырые RSSI train.
        @param y Метки.
        @return Время, с.
        """
        t0 = perf_counter()
        self.x_train, self.y_train = self.norm.full(raw), y
        return perf_counter() - t0

    def fit(self, rmax):
        """!
        @brief SVD в общем 520-мерном пространстве для каждого класса.
        @param rmax Максимальный ранг.
        @return Время обучения, с.
        """
        t0 = perf_counter()
        self.classifier.fit_labeled(self.x_train, self.y_train, rmax)
        return perf_counter() - t0

    def prepare_queries(self, raw):
        """!
        @brief Нормализует отпечатки так же, как train.
        @param raw Сырые RSSI.
        """
        self.x_query = self.norm.full(raw)

    def predict(self, r):
        """!
        @brief Распознавание в общем пространстве.
        @param r Ранг.
        @return Метки.
        """
        return self.classifier.predict_shared(self.x_query, r)

    def usable_ranks(self, ranks):
        """!
        @brief Ранги для полного представления.
        @details Как в исходном скрипте, ограничение берётся по базису
        первого класса и по 520.
        @param ranks Запрошенные ранги.
        @return Отфильтрованный список.
        """
        first = self.classifier.classes[0]
        max_rank = min(self.classifier.basis_rank(first), 520)
        return [r for r in ranks if r <= max_rank]


class CompactRepresentation(Representation):
    """!
    @brief Compact-вектор: только обнаруженные RSSI + нули до Mmax класса.

    @details У каждого класса своя размерность Mmax, поэтому отпечаток при
    распознавании отдельно упаковывается под Mmax каждого класса (с кэшем по
    одинаковым Mmax). Упаковка входит во время распознавания — как в
    исходном скрипте.
    """

    name = "compact"
    label = "Обрезанные данные (Mmax)"

    def __init__(self, normalizer: RssiNormalizer):
        """!
        @brief Создаёт compact-представление.
        @param normalizer Нормализатор RSSI.
        """
        super().__init__(normalizer)
        ## @brief Компактные train-матрицы по классам.
        self.class_train: Dict[int, np.ndarray] = {}
        ## @brief Mmax каждого класса.
        self.mmax_by_class: Dict[int, int] = {}
        ## @brief Числа обнаруженных AP по измерениям каждого класса.
        self.counts_by_class: Dict[int, np.ndarray] = {}
        self.raw_query = None

    def prepare_train(self, raw, y):
        """!
        @brief Строит compact-матрицы и Mmax всех классов.
        @param raw Сырые RSSI train.
        @param y Метки.
        @return Время построения, с.
        @exception ValueError Если в классе нет ни одного обнаруженного AP.
        """
        t0 = perf_counter()
        self.class_train, self.mmax_by_class, self.counts_by_class = {}, {}, {}
        for c in np.unique(y):
            xc, mmax, counts = self.norm.compact_class(raw[y == c])
            if mmax == 0:
                raise ValueError(f"Класс {c}: нет ни одного обнаруженного AP в train.")
            self.class_train[int(c)] = xc
            self.mmax_by_class[int(c)] = mmax
            self.counts_by_class[int(c)] = counts
        return perf_counter() - t0

    def fit(self, rmax):
        """!
        @brief SVD каждой compact-матрицы класса.
        @param rmax Максимальный ранг.
        @return Время обучения, с.
        """
        t0 = perf_counter()
        self.classifier.fit(self.class_train, rmax)
        return perf_counter() - t0

    def prepare_queries(self, raw):
        """!
        @brief Запоминает сырые отпечатки (упаковка будет внутри predict).
        @param raw Сырые RSSI.
        """
        self.raw_query = raw

    def predict(self, r):
        """!
        @brief Распознавание с упаковкой под Mmax каждого класса.
        @param r Ранг.
        @return Метки.
        """
        cache: Dict[int, np.ndarray] = {}

        def features_for(c):
            mmax = self.mmax_by_class[c]
            if mmax not in cache:
                cache[mmax] = self.norm.compact_samples(self.raw_query, mmax)
            return cache[mmax]
        return self.classifier.predict(features_for, r)


class FisherRepresentation(Representation):
    """!
    @brief K лучших WAP по критерию Фишера -> [0, 1] -> единичная энергия.

    @details Оценки Фишера считаются по train в шкале [0, 1] (до нормирования
    энергии), затем остаются K столбцов с наибольшими оценками. Дальше всё как
    в полном представлении, но в K-мерном пространстве.
    """

    name = "fisher"
    label = "Отбор WAP по Фишеру"

    def __init__(self, normalizer: RssiNormalizer, k: int,
                 scores: Optional[np.ndarray] = None):
        """!
        @brief Создаёт представление.
        @param normalizer Нормализатор RSSI.
        @param k Сколько WAP оставить.
        @param scores Готовые оценки Фишера (чтобы не считать для каждого K).
        """
        super().__init__(normalizer)
        ## @brief Число отобранных WAP.
        self.k = k
        ## @brief Оценки Фишера всех 520 WAP.
        self.scores = scores
        ## @brief Индексы отобранных WAP.
        self.selected = None
        self.x_train = self.y_train = self.x_query = None
        self.name = f"fisher-{k}"

    def prepare_train(self, raw, y):
        """!
        @brief Оценки Фишера, отбор K WAP, нормализация train.
        @param raw Сырые RSSI train.
        @param y Метки.
        @return Время, с.
        """
        t0 = perf_counter()
        unit = self.norm.unit(raw)
        if self.scores is None:
            self.scores = FisherCriterion.feature_scores(unit, y)
        self.selected = FisherCriterion.top_features(self.scores, self.k)
        self.x_train = RssiMath.normalize_energy(unit[:, self.selected])
        self.y_train = y
        return perf_counter() - t0

    def fit(self, rmax):
        """!
        @brief SVD каждого класса в пространстве отобранных WAP.
        @param rmax Максимальный ранг.
        @return Время обучения, с.
        """
        t0 = perf_counter()
        self.classifier.fit_labeled(self.x_train, self.y_train, rmax)
        return perf_counter() - t0

    def prepare_queries(self, raw):
        """!
        @brief Те же K столбцов и та же нормализация для отпечатков.
        @param raw Сырые RSSI.
        """
        self.x_query = RssiMath.normalize_energy(self.norm.unit(raw)[:, self.selected])

    def predict(self, r):
        """!
        @brief Распознавание в пространстве отобранных WAP.
        @param r Ранг.
        @return Метки.
        """
        return self.classifier.predict_shared(self.x_query, r)

    def separability(self) -> float:
        """!
        @brief Критерий Фишера tr(Sb)/tr(Sw) для обучающих признаков.
        @return Значение J.
        """
        return FisherCriterion.trace_ratio(self.x_train, self.y_train)


class ReportFormatter:
    """!
    @brief Строки текстового отчёта в формате исходного скрипта.
    """

    @staticmethod
    def accuracy_line(name: str, acc: float, bacc: float, facc: float,
                      width: int = 68) -> str:
        """!
        @brief Строка «rank=…  acc=…  building=…  floor=…».
        @param name Префикс строки.
        @param acc Точность по классу.
        @param bacc Точность по зданию.
        @param facc Точность по этажу.
        @param width Ширина поля префикса (выравнивание пробелами).
        @return Строка.
        """
        return (f"{name:{width}s} "
                f"acc={acc * 100:6.2f}%  "
                f"building={bacc * 100:6.2f}%  "
                f"floor={facc * 100:6.2f}%")

    @staticmethod
    def compact_statistics(classes, counts_by_class, mmax_by_class) -> List[str]:
        """!
        @brief Таблица Mmax по классам.
        @param classes Метки классов.
        @param counts_by_class Счётчики обнаруженных AP по классам.
        @param mmax_by_class Mmax по классам.
        @return Список строк.
        """
        lines = ["\n== Mmax для каждого класса ==", "  class   Nc       min   mean   max=Mmax"]
        for c in classes:
            counts = counts_by_class[int(c)]
            lines.append(f"  {int(c):5d}  {len(counts):5d}  "
                         f"{counts.min():7d} {counts.mean():7.2f} {mmax_by_class[int(c)]:9d}")
        lines.append(f"  общий диапазон Mmax: "
                     f"{min(mmax_by_class.values())} .. {max(mmax_by_class.values())}")
        return lines

    @staticmethod
    def rank_table(rows: Sequence[RankResult], title: str =
                   "СВОДНАЯ ТАБЛИЦА: полный вектор vs compact-вектор") -> List[str]:
        """!
        @brief Сводная таблица по всем представлениям и рангам.
        @param rows Результаты.
        @param title Заголовок таблицы.
        @return Список строк.
        """
        lines = ["\n" + "=" * 112, title, "=" * 112,
                 f"{'Представление':13s} {'rank':>6s} {'train, c':>12s} "
                 f"{'recognition, c':>16s} {'accuracy':>11s} {'building':>11s} {'floor':>11s}",
                 "-" * 112]
        for row in rows:
            lines.append(f"{row.representation:13s} "
                         f"{row.rank:6d} "
                         f"{row.train_time:12.4f} "
                         f"{row.recognition_time:16.4f} "
                         f"{row.accuracy * 100:10.2f}% "
                         f"{row.building * 100:10.2f}% "
                         f"{row.floor * 100:10.2f}%")
        return lines

    @staticmethod
    def best_line(tag: str, row: RankResult) -> str:
        """!
        @brief Строка «лучший результат» для представления.
        @param tag Метка, например "FULL:   ".
        @param row Лучшая строка.
        @return Строка.
        """
        return (f"  {tag} rank={row.rank}, "
                f"acc={row.accuracy * 100:.2f}%, "
                f"train={row.train_time:.4f} c, "
                f"recognition={row.recognition_time:.4f} c")


def best_row(rows: Sequence[RankResult], representation: str) -> RankResult:
    """!
    @brief Строка с максимальной точностью для представления.
    @param rows Все результаты.
    @param representation Имя представления.
    @return Лучшая строка (при равенстве — первая по рангу).
    """
    candidates = [r for r in rows if r.representation == representation]
    return max(candidates, key=lambda r: r.accuracy)


class RankStudy:
    """!
    @brief Прогон одного представления по списку рангов на валидации.
    """

    def __init__(self, log: LogFn, name_width: int = 68):
        """!
        @brief Создаёт исследование.
        @param log Функция вывода строки отчёта.
        @param name_width Ширина поля «rank=…» в строках отчёта.
        """
        ## @brief Вывод отчёта.
        self.log = log
        ## @brief Ширина поля «rank=…».
        self.name_width = name_width

    def run(self, rep: Representation, train_time: float, ranks: Sequence[int],
            y_true: np.ndarray, quiet: bool = False) -> List[RankResult]:
        """!
        @brief Распознаёт валидацию для каждого ранга и считает метрики.
        @details Время распознавания замеряется только вокруг rep.predict().
        @param rep Обученное представление с подготовленными отпечатками.
        @param train_time Время обучения (кладётся в каждую строку).
        @param ranks Ранги (уже отфильтрованные usable_ranks()).
        @param y_true Истинные метки валидации.
        @param quiet Не печатать построчно.
        @return Список RankResult.
        """
        rows = []
        for r in ranks:
            t0 = perf_counter()
            pred = rep.predict(r)
            recognition_time = perf_counter() - t0
            acc, bacc, facc = ClassificationMetrics.all(pred, y_true)
            if not quiet:
                self.log(ReportFormatter.accuracy_line(f"  rank={r:2d}", acc, bacc, facc,
                                                      self.name_width))
            rows.append(RankResult(rep.name, r, train_time, recognition_time,
                                   acc, bacc, facc))
        return rows


class UserGroupCheck:
    """!
    @brief Проверка обобщения на новых пользователях (GroupKFold по USERID).

    @details Пользователи train случайно делятся на фолды; для каждого фолда
    модель учится на остальных пользователях и проверяется на отложенных.
    """

    def __init__(self, normalizer: RssiNormalizer, rng: np.random.Generator,
                 n_folds: int, log: LogFn):
        """!
        @brief Создаёт проверку.
        @param normalizer Нормализатор RSSI.
        @param rng Генератор (общий для всех проверок — как в исходном скрипте).
        @param n_folds Число фолдов.
        @param log Вывод отчёта.
        """
        self.norm = normalizer
        self.rng = rng
        self.n_folds = n_folds
        self.log = log

    def run(self, factory: Callable[[], Representation], title: str,
            raw: np.ndarray, y: np.ndarray, users: np.ndarray, rank: int) -> GroupCheckResult:
        """!
        @brief Выполняет проверку для одного представления.
        @param factory Функция, создающая новое необученное представление.
        @param title Заголовок раздела отчёта.
        @param raw Сырые RSSI train.
        @param y Метки train.
        @param users USERID train.
        @param rank Ранг SVD.
        @return GroupCheckResult.
        """
        folds = GroupSplitter.folds(users, self.n_folds, self.rng)
        self.log(f"\n== {title} ==")
        accs, holds = [], []
        rep = None
        for i, hold in enumerate(folds):
            m = GroupSplitter.holdout_mask(users, hold)
            rep = factory()
            rep.prepare_train(raw[~m], y[~m])
            rep.fit(rank)
            rep.prepare_queries(raw[m])
            acc = ClassificationMetrics.accuracy(rep.predict(rank), y[m])
            accs.append(acc)
            holds.append(sorted(hold.tolist()))
            self.log(f"  fold {i}: hold-out users {sorted(hold.tolist())}: "
                     f"acc={acc * 100:.2f}%")
        self.log(f"  среднее по фолдам: {np.mean(accs) * 100:.2f}%")
        return GroupCheckResult(rep.name if rep else "", rank, holds, accs)


@dataclass
class FisherResult:
    """!
    @brief Результаты исследования по Фишеру.
    """
    ## @brief Оценки Фишера всех WAP (в порядке номеров).
    scores: np.ndarray
    ## @brief Исследованные размеры K.
    sizes: List[int]
    ## @brief Ранги (столбцы сетки).
    ranks: List[int]
    ## @brief Сетка точности (len(sizes) x len(ranks)), NaN — ранг недоступен.
    accuracy: np.ndarray
    ## @brief Сетка времени распознавания, с.
    recognition: np.ndarray
    ## @brief Время обучения для каждого K, с.
    train_times: List[float]
    ## @brief Критерий tr(Sb)/tr(Sw) для каждого K.
    separability: List[float]
    ## @brief Все строки результатов (для сводной таблицы).
    rows: List[RankResult]


class FisherStudy:
    """!
    @brief Исследование: сколько WAP по Фишеру и какой ранг нужны.
    """

    def __init__(self, normalizer: RssiNormalizer, log: LogFn, name_width: int = 68):
        """!
        @brief Создаёт исследование.
        @param normalizer Нормализатор RSSI.
        @param log Вывод отчёта.
        @param name_width Ширина поля «rank=…» в строках отчёта.
        """
        self.norm = normalizer
        self.log = log
        self.name_width = name_width

    def run(self, xtr_raw, ytr, xva_raw, yva, sizes, ranks) -> FisherResult:
        """!
        @brief Для каждого K обучает SVD-классификатор и перебирает ранги.
        @param xtr_raw Сырые RSSI train.
        @param ytr Метки train.
        @param xva_raw Сырые RSSI валидации.
        @param yva Метки валидации.
        @param sizes Размеры K.
        @param ranks Ранги.
        @return FisherResult.
        """
        scores = FisherCriterion.feature_scores(self.norm.unit(xtr_raw), ytr)
        n_pos = int((scores > 0).sum())
        self.log("\n== Критерий Фишера: отбор WAP ==")
        self.log(f"  WAP с ненулевой оценкой: {n_pos} из {scores.size}")
        top = FisherCriterion.top_features(scores, 10)
        self.log("  10 лучших WAP: " + ", ".join(
            f"WAP{j + 1:03d}({scores[j]:.3f})" for j in top))

        sizes = sorted({min(int(k), scores.size) for k in sizes if int(k) > 0})
        acc = np.full((len(sizes), len(ranks)), np.nan)
        rec = np.full((len(sizes), len(ranks)), np.nan)
        train_times, sep, rows = [], [], []
        study = RankStudy(self.log, self.name_width)
        for i, k in enumerate(sizes):
            rep = FisherRepresentation(self.norm, k, scores)
            rep.prepare_train(xtr_raw, ytr)
            t_train = rep.fit(max(ranks))
            rep.prepare_queries(xva_raw)
            j_val = rep.separability()
            self.log(f"\n-- K = {k} WAP: train {t_train:.4f} c, "
                     f"tr(Sb)/tr(Sw) = {j_val:.4f}")
            k_rows = study.run(rep, t_train, rep.usable_ranks(ranks), yva)
            for row in k_rows:
                j = list(ranks).index(row.rank)
                acc[i, j] = row.accuracy
                rec[i, j] = row.recognition_time
            rows.extend(k_rows)
            train_times.append(t_train)
            sep.append(j_val)
        return FisherResult(scores, sizes, list(ranks), acc, rec, train_times, sep, rows)


@dataclass
class PrototypeResult:
    """!
    @brief Результаты распознавания по эталонам классов.
    """
    ## @brief Метки классов (порядок строк prototypes).
    classes: np.ndarray
    ## @brief Эталоны (13 x 520) в пространстве полного представления.
    prototypes: np.ndarray
    ## @brief Число train-векторов, усреднённых в каждом эталоне.
    counts: np.ndarray
    ## @brief Число валидационных отпечатков каждого класса.
    val_counts: np.ndarray
    ## @brief Строка итогов для скалярного произведения.
    dot: RankResult
    ## @brief Строка итогов для косинуса (эталоны единичной длины).
    cosine: RankResult
    ## @brief Точность по классам, скалярное произведение.
    dot_per_class: np.ndarray
    ## @brief Точность по классам, косинус.
    cosine_per_class: np.ndarray


class PrototypeStudy:
    """!
    @brief Исследование: эталон класса = среднее его векторов, распознавание
    по скалярному произведению.

    @details Векторы берутся в полном представлении (520 WAP -> [0, 1] ->
    единичная энергия), как у full-520 SVD. Для каждого класса считается
    эталон, затем каждый валидационный отпечаток скалярно умножается на все
    13 эталонов и относится к классу с наибольшим произведением. Для
    сравнения тот же расчёт повторяется с эталонами единичной длины
    (косинус угла).
    """

    def __init__(self, normalizer: RssiNormalizer, log: LogFn):
        """!
        @brief Создаёт исследование.
        @param normalizer Нормализатор RSSI.
        @param log Вывод отчёта.
        """
        self.norm = normalizer
        self.log = log

    def _evaluate(self, name: str, clf: PrototypeClassifier, xtr, ytr, xva, yva):
        """!
        @brief Обучает один вариант и распознаёт валидацию.
        @param name Имя варианта для таблиц.
        @param clf Необученный классификатор.
        @param xtr Признаки train.
        @param ytr Метки train.
        @param xva Признаки валидации.
        @param yva Метки валидации.
        @return (RankResult, точность по классам).
        """
        t0 = perf_counter()
        clf.fit(xtr, ytr)
        train_time = perf_counter() - t0
        t0 = perf_counter()
        pred = clf.predict(xva)
        rec_time = perf_counter() - t0
        acc, bacc, facc = ClassificationMetrics.all(pred, yva)
        row = RankResult(name, 1, train_time, rec_time, acc, bacc, facc)
        return row, ClassificationMetrics.per_class_accuracy(pred, yva, clf.classes)

    def run(self, xtr_raw, ytr, xva_raw, yva) -> PrototypeResult:
        """!
        @brief Выполняет исследование и печатает отчёт.
        @param xtr_raw Сырые RSSI train.
        @param ytr Метки train.
        @param xva_raw Сырые RSSI валидации.
        @param yva Метки валидации.
        @return PrototypeResult.
        """
        xtr, xva = self.norm.full(xtr_raw), self.norm.full(xva_raw)
        dot_clf = PrototypeClassifier(normalize=False)
        cos_clf = PrototypeClassifier(normalize=True)
        dot, dot_pc = self._evaluate("эталон·x", dot_clf, xtr, ytr, xva, yva)
        cos, cos_pc = self._evaluate("cos(эталон,x)", cos_clf, xtr, ytr, xva, yva)
        classes = dot_clf.classes
        val_counts = np.array([int((yva == c).sum()) for c in classes])
        norms = np.linalg.norm(dot_clf.prototypes, axis=1)

        self.log("\n== Эталоны классов: скалярное произведение ==")
        self.log("  эталон класса = сумма нормированных векторов класса / их количество")
        self.log(f"  время построения 13 эталонов: {dot.train_time:.4f} c, "
                 f"распознавания: {dot.recognition_time:.4f} c")
        self.log(f"  скалярное произведение: acc={dot.accuracy * 100:6.2f}%  "
                 f"building={dot.building * 100:6.2f}%  floor={dot.floor * 100:6.2f}%")
        self.log(f"  косинус (эталон длины 1): acc={cos.accuracy * 100:6.2f}%  "
                 f"building={cos.building * 100:6.2f}%  floor={cos.floor * 100:6.2f}%")
        self.log("  class  N train  N val  ||эталон||  acc(скаляр)  acc(косинус)")
        for k, c in enumerate(classes):
            fmt = lambda v: "     —" if np.isnan(v) else f"{v * 100:6.2f}%"
            self.log(f"  {int(c):5d}  {int(dot_clf.counts[k]):7d}  {int(val_counts[k]):5d}  "
                     f"{norms[k]:10.4f}  {fmt(dot_pc[k]):>11s}  {fmt(cos_pc[k]):>12s}")
        return PrototypeResult(classes, dot_clf.prototypes, dot_clf.counts, val_counts,
                               dot, cos, dot_pc, cos_pc)


@dataclass
class ExperimentReport:
    """!
    @brief Всё, что даёт эксперимент: таблицы, статистики, проверки.
    """
    ## @brief Строки full и compact.
    rows: List[RankResult] = field(default_factory=list)
    ## @brief Метки классов.
    classes: np.ndarray = None
    ## @brief Mmax по классам.
    mmax_by_class: Dict[int, int] = field(default_factory=dict)
    ## @brief Счётчики обнаруженных AP по классам.
    counts_by_class: Dict[int, np.ndarray] = field(default_factory=dict)
    ## @brief Проверки по USERID.
    group_checks: List[GroupCheckResult] = field(default_factory=list)
    ## @brief Результаты по Фишеру (None, если отключено).
    fisher: Optional[FisherResult] = None
    ## @brief Результаты по эталонам (None, если отключено).
    prototypes: Optional[PrototypeResult] = None
    ## @brief Полное время, с.
    total_time: float = 0.0
    ## @brief Весь текст отчёта.
    log_lines: List[str] = field(default_factory=list)


class ExperimentRunner:
    """!
    @brief Весь эксперимент: full vs compact по рангам, USERID, эталоны, Фишер.

    @details Порядок шагов и текст вывода повторяют исходный скрипт, затем
    добавляется раздел по Фишеру. Каждая строка отчёта передаётся в log
    сразу, поэтому окно может показывать прогресс.
    """

    def __init__(self, train: UjiDataset, val: UjiDataset,
                 cfg: Optional[ExperimentConfig] = None,
                 log: Optional[LogFn] = None,
                 normalizer: Optional[RssiNormalizer] = None):
        """!
        @brief Создаёт эксперимент.
        @param train Обучающая выборка.
        @param val Валидационная выборка.
        @param cfg Параметры (по умолчанию из config).
        @param log Вывод строк (по умолчанию print).
        @param normalizer Нормализатор RSSI.
        """
        self.train, self.val = train, val
        self.cfg = cfg or ExperimentConfig()
        self.norm = normalizer or RssiNormalizer()
        self._external_log = log or print
        self.report = ExperimentReport()

    def log(self, line: str) -> None:
        """!
        @brief Выводит строку и сохраняет её в отчёте.
        @param line Строка.
        """
        self.report.log_lines.append(line)
        self._external_log(line)

    def run(self) -> ExperimentReport:
        """!
        @brief Выполняет эксперимент целиком.
        @return ExperimentReport.
        """
        total_t0 = perf_counter()
        cfg, rep = self.cfg, self.report
        rng = np.random.default_rng(cfg.seed)
        ranks = sorted(set(int(r) for r in cfg.ranks if int(r) > 0))
        rmax = max(ranks)

        xtr_raw, ytr = self.train.wap_matrix(), self.train.labels()
        xva_raw, yva = self.val.wap_matrix(), self.val.labels()
        classes = np.unique(ytr)
        rep.classes = classes

        self.log(f"train {xtr_raw.shape}, val {xva_raw.shape}, "
                 f"classes(building*10+floor)={len(classes)}")
        if self.val.cols.space is not None:
            self.log(f"SPACEID в валидации: "
                     f"{sorted(self.val.df[self.val.cols.space].unique())} "
                     "-> класс = здание+этаж")
        if self.train.cols.user is not None and self.val.cols.user is not None:
            self.log(f"USERID train={sorted(self.train.df[self.train.cols.user].unique())}, "
                     f"val={sorted(self.val.df[self.val.cols.user].unique())}\n")

        # ---------------- FULL 520 ----------------
        full = FullRepresentation(self.norm)
        t0 = perf_counter()
        full.prepare_train(xtr_raw, ytr)
        full.prepare_queries(xva_raw)
        prep_full_time = perf_counter() - t0
        self.log("== SVD: полные данные 520 признаков ==")
        train_full_time = full.fit(rmax)
        self.log(f"  время обучения (13 SVD): {train_full_time:.4f} c")
        self.log(f"  время подготовки full:   {prep_full_time:.4f} c")
        study = RankStudy(self.log, cfg.name_width)
        rep.rows.extend(study.run(full, train_full_time, full.usable_ranks(ranks), yva))

        # ---------------- COMPACT ----------------
        self.log("\n== SVD: обрезанные данные, отдельный Mmax для каждого из 13 классов ==")
        compact = CompactRepresentation(self.norm)
        compact_build_time = compact.prepare_train(xtr_raw, ytr)
        train_compact_time = compact.fit(rmax)
        compact.prepare_queries(xva_raw)
        rep.mmax_by_class = compact.mmax_by_class
        rep.counts_by_class = compact.counts_by_class
        for line in ReportFormatter.compact_statistics(classes, compact.counts_by_class,
                                                       compact.mmax_by_class):
            self.log(line)
        self.log(f"  время обучения (13 SVD): {train_compact_time:.4f} c")
        self.log(f"  время построения compact train-матриц: {compact_build_time:.4f} c")
        self.log(f"  максимальный общий сравнимый ранг: {compact.classifier.min_rank()}")
        rep.rows.extend(study.run(compact, train_compact_time,
                                  compact.usable_ranks(ranks), yva))

        # ---------------- сводка ----------------
        for line in ReportFormatter.rank_table(rep.rows):
            self.log(line)
        best_full = best_row(rep.rows, "full-520")
        best_compact = best_row(rep.rows, "compact")
        self.log("\n== Лучшие результаты ==")
        self.log(ReportFormatter.best_line("FULL:   ", best_full))
        self.log(ReportFormatter.best_line("COMPACT:", best_compact))
        self.log("\n== Сравнение лучшего результата ==")
        self.log(f"  Δ accuracy (compact - full): "
                 f"{(best_compact.accuracy - best_full.accuracy) * 100:+.2f} п.п.")
        self.log(f"  Δ train time: "
                 f"{best_compact.train_time - best_full.train_time:+.4f} c")
        self.log(f"  Δ recognition time: "
                 f"{best_compact.recognition_time - best_full.recognition_time:+.4f} c")

        # ---------------- USERID ----------------
        if cfg.group_check and self.train.cols.user is not None:
            users = self.train.users()
            checker = UserGroupCheck(self.norm, rng, cfg.folds, self.log)
            rep.group_checks.append(checker.run(
                lambda: FullRepresentation(self.norm),
                "Group check USERID, full 520, только SVD",
                xtr_raw, ytr, users, best_full.rank))
            rep.group_checks.append(checker.run(
                lambda: CompactRepresentation(self.norm),
                "Group check USERID, compact, только SVD",
                xtr_raw, ytr, users, best_compact.rank))

        # ---------------- эталоны ----------------
        if cfg.prototypes:
            pr = PrototypeStudy(self.norm, self.log).run(xtr_raw, ytr, xva_raw, yva)
            rep.prototypes = pr
            self.log(f"  Δ accuracy (скалярное - лучший full SVD): "
                     f"{(pr.dot.accuracy - best_full.accuracy) * 100:+.2f} п.п.")

        # ---------------- Фишер ----------------
        if cfg.fisher and cfg.fisher_sizes:
            fs = FisherStudy(self.norm, self.log, cfg.name_width)
            rep.fisher = fs.run(xtr_raw, ytr, xva_raw, yva, cfg.fisher_sizes, ranks)
            best_f = max(rep.fisher.rows, key=lambda r: r.accuracy)
            self.log("\n== Лучший результат по Фишеру ==")
            self.log(ReportFormatter.best_line(f"{best_f.representation}:", best_f))
            self.log(f"  Δ accuracy (fisher - full): "
                     f"{(best_f.accuracy - best_full.accuracy) * 100:+.2f} п.п.")

        rep.total_time = perf_counter() - total_t0
        self.log(f"\nОбщее время выполнения: {rep.total_time:.2f} c")
        return rep


def parse_int_list(text: str) -> List[int]:
    """!
    @brief Разбирает строку вида "1, 3, 5 10" в список положительных целых.
    @param text Строка из поля ввода.
    @return Список чисел без повторов, по возрастанию.
    @exception ValueError Если встретилось не число или список пуст.
    """
    parts = [p for p in text.replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    values = sorted({int(p) for p in parts})
    if not values or values[0] <= 0:
        raise ValueError("нужен список положительных целых чисел")
    return values
