# -*- coding: utf-8 -*-
"""!
@file research.py
@brief Библиотека исследования редукции данных: отбор точек доступа по
критерию Фишера, SVD-подпространства классов разного размера, эталоны классов.

@details Основная часть перенесена из uji_svd_ap_selection.py без изменения
результатов (та же сетка M x r, те же формулы, тот же отбор столбцов, медиана
времени по нескольким повторам). Проверка обобщения по USERID (фолды) по
просьбе убрана. Схема:
  1. сырые RSSI приводятся к [0, 1] (100 -> -105 дБм);
  2. по train для каждого WAP считается критерий Фишера, отбираются M
     столбцов с наибольшим значением — набор общий для всех измерений;
  3. в R^M для каждого класса строится SVD, первые r правых сингулярных
     векторов образуют базис класса;
  4. распознавание: те же столбцы -> нормирование по энергии -> класс с
     максимальной энергией проекции.
При M = 520 отбор — просто перестановка столбцов, поэтому строка M = 520 —
эталон «полная матрица».

Основные классы:
- ExperimentConfig — параметры;
- GridResult — одна клетка сетки (M, r);
- ApSelectionModel — модель при фиксированном наборе столбцов: обучение
  базисов и онлайн-распознавание;
- ApSelectionStudy — вся сетка M x r, лучшие ранги, допуски, диагностика;
- PrototypeStudy — эталоны классов и распознавание по скалярному произведению;
- ExperimentRunner — эксперимент целиком, результат — ExperimentReport.

Все формулы (SVD, проекции, критерий Фишера, метрики, число умножений) — в
math_core.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config
from .data import RssiNormalizer, UjiDataset
from .math_core import (ClassificationMetrics, FisherCriterion,
                        PrototypeClassifier, SubspaceClassifier)

## @brief Тип функции вывода строки отчёта.
LogFn = Callable[[str], None]

## @brief Линия-разделитель отчёта (как в исходном скрипте).
RULE = "=" * 78


@dataclass
class ExperimentConfig:
    """!
    @brief Параметры исследования.
    """
    ## @brief Размерности M сокращённого пространства (520 — полная матрица).
    m_grid: List[int] = field(default_factory=lambda: list(config.M_GRID))
    ## @brief Ранги r (число базисных векторов класса), всегда r < M.
    ranks: List[int] = field(default_factory=lambda: list(config.RANKS))
    ## @brief Повторов замера времени распознавания (берётся медиана).
    timing_repeats: int = config.TIMING_REPEATS
    ## @brief Выполнять ли исследование эталонов (скалярное произведение).
    prototypes: bool = True


@dataclass
class GridResult:
    """!
    @brief Результат одной клетки сетки: размерность M и ранг r.
    """
    ## @brief Число отобранных WAP.
    m: int
    ## @brief Ранг базиса класса.
    r: int
    ## @brief Время офлайн-обучения (сокращение + нормирование + 13 SVD), с.
    train_time: float
    ## @brief Медиана времени распознавания всей валидации, с.
    rec_time: float
    ## @brief Доля верных классов.
    acc: float
    ## @brief Доля верных зданий.
    building: float
    ## @brief Доля верных этажей.
    floor: float
    ## @brief Теоретическое число умножений на один отпечаток.
    mac: int
    ## @brief Сколько разных классов встретилось в ответах.
    n_pred_classes: int


def median_time(func: Callable[[], object], repeats: int) -> Tuple[object, float]:
    """!
    @brief Медиана времени выполнения функции по нескольким повторам.
    @param func Функция без аргументов.
    @param repeats Число повторов (не меньше 1).
    @return (результат последнего вызова, медиана времени в секундах).
    """
    times, result = [], None
    for _ in range(max(1, repeats)):
        t0 = perf_counter()
        result = func()
        times.append(perf_counter() - t0)
    return result, float(np.median(times))


class ApSelectionModel:
    """!
    @brief SVD-классификатор на фиксированном наборе отобранных WAP.

    @details Офлайн: train сокращается до выбранных столбцов, строки
    нормируются по энергии, для каждого класса строится SVD-базис.
    Онлайн (recognize): выборка тех же столбцов, нормирование, проекция,
    решение — именно это и замеряется по времени.
    """

    def __init__(self, columns: np.ndarray, normalizer: RssiNormalizer):
        """!
        @brief Создаёт модель.
        @param columns Индексы отобранных WAP (по возрастанию).
        @param normalizer Нормализатор RSSI.
        """
        ## @brief Индексы отобранных WAP.
        self.columns = columns
        ## @brief Нормализатор.
        self.norm = normalizer
        ## @brief SVD-классификатор.
        self.classifier = SubspaceClassifier()

    def fit(self, x_scaled: np.ndarray, y: np.ndarray, rmax: int) -> float:
        """!
        @brief Офлайн-обучение базисов классов.
        @param x_scaled Train, приведённый к [0, 1] (N x 520).
        @param y Метки классов.
        @param rmax Максимальный ранг.
        @return Время обучения, с.
        """
        t0 = perf_counter()
        x_train = self.norm.normalize_rows(x_scaled[:, self.columns])
        self.classifier.fit_labeled(x_train, y, rmax)
        return perf_counter() - t0

    def usable_ranks(self, ranks: Sequence[int]) -> List[int]:
        """!
        @brief Допустимые ранги: строго меньше M и не больше размера базисов.
        @param ranks Запрошенные ранги.
        @return Отфильтрованный список.
        """
        limit = min(len(self.columns) - 1, self.classifier.min_rank())
        return [r for r in ranks if r <= limit]

    def recognize(self, x_scaled: np.ndarray, r: int) -> np.ndarray:
        """!
        @brief Полный онлайн-путь распознавания.
        @param x_scaled Отпечатки, приведённые к [0, 1] (N x 520).
        @param r Ранг.
        @return Предсказанные метки.
        """
        z = self.norm.normalize_rows(x_scaled[:, self.columns])
        return self.classifier.predict_shared(z, r)


@dataclass
class ToleranceResult:
    """!
    @brief Минимальная размерность M при допуске на потерю точности.
    """
    ## @brief Допуск, доля (0.01 = 1 п.п.).
    tolerance: float
    ## @brief Лучшая строка при найденном M или None.
    row: Optional[GridResult]
    ## @brief Во сколько раз меньше умножений, чем у полной матрицы.
    speedup: float = 0.0
    ## @brief Память базисов относительно полной матрицы, доля.
    memory: float = 0.0


@dataclass
class DegeneracyResult:
    """!
    @brief Диагностика вырождения на лучшей сокращённой конфигурации.
    """
    ## @brief Размерность и ранг.
    m: int
    r: int
    ## @brief Классы и сколько раз каждый предсказан.
    pred_classes: np.ndarray
    pred_counts: np.ndarray
    ## @brief Классы и сколько раз каждый встречается в валидации.
    true_classes: np.ndarray
    true_counts: np.ndarray
    ## @brief Точность ответа «всегда самый частый класс».
    majority: float
    ## @brief Достигнутая точность.
    accuracy: float
    ## @brief Отпечатков, где не видна ни одна отобранная AP.
    empty: int


@dataclass
class ApSelectionResult:
    """!
    @brief Результаты исследования отбора точек доступа.
    """
    ## @brief Оценки Фишера всех WAP (в порядке номеров).
    scores: np.ndarray
    ## @brief Время расчёта критерия Фишера, с.
    fisher_time: float
    ## @brief Число признаков (520).
    n_features: int
    ## @brief Исследованные M.
    m_grid: List[int]
    ## @brief Ранги (столбцы сетки).
    ranks: List[int]
    ## @brief Все клетки сетки.
    rows: List[GridResult]
    ## @brief Лучшая строка для каждого M.
    best_by_m: Dict[int, GridResult]
    ## @brief Отобранные столбцы для каждого M.
    columns_by_m: Dict[int, np.ndarray]
    ## @brief Допуски.
    tolerances: List[ToleranceResult]
    ## @brief Диагностика вырождения (None, если сокращённых M нет).
    degeneracy: Optional[DegeneracyResult]

    @property
    def full(self) -> GridResult:
        """!
        @brief Лучшая строка полной матрицы (M = 520).
        @return GridResult.
        """
        return self.best_by_m[self.n_features]

    def grid(self, attr: str) -> np.ndarray:
        """!
        @brief Сетка значения по клеткам (len(m_grid) x len(ranks)).
        @param attr Имя поля GridResult, например "acc" или "rec_time".
        @return Матрица; NaN — ранг при этом M недопустим.
        """
        out = np.full((len(self.m_grid), len(self.ranks)), np.nan)
        for row in self.rows:
            if row.m in self.m_grid and row.r in self.ranks:
                out[self.m_grid.index(row.m), self.ranks.index(row.r)] = getattr(row, attr)
        return out


class ApSelectionStudy:
    """!
    @brief Исследование «отбор M WAP по Фишеру x ранг SVD».

    @details Повторяет main() из uji_svd_ap_selection.py без проверки по
    USERID: сетка M x r, сводная таблица лучших рангов, минимальная M при
    допусках 0.5 / 1 / 2 / 5 п.п. и диагностика вырождения.
    """

    ## @brief Допуски на потерю точности, доли.
    TOLERANCES = (0.005, 0.01, 0.02, 0.05)

    def __init__(self, normalizer: RssiNormalizer, log: LogFn):
        """!
        @brief Создаёт исследование.
        @param normalizer Нормализатор RSSI.
        @param log Вывод строк отчёта.
        """
        self.norm = normalizer
        self.log = log

    def run(self, xtr_scaled, ytr, xva_scaled, yva, cfg: ExperimentConfig) -> ApSelectionResult:
        """!
        @brief Выполняет всё исследование.
        @param xtr_scaled Train в [0, 1].
        @param ytr Метки train.
        @param xva_scaled Валидация в [0, 1].
        @param yva Метки валидации.
        @param cfg Параметры.
        @return ApSelectionResult.
        @exception RuntimeError Если не получено ни одного результата.
        """
        classes = np.unique(ytr)
        n_features = xtr_scaled.shape[1]
        ranks = sorted(set(cfg.ranks))

        t0 = perf_counter()
        scores = FisherCriterion.feature_scores(xtr_scaled, ytr)
        fisher_time = perf_counter() - t0
        self.log(f"\nКритерий Фишера посчитан за {fisher_time:.4f} с")
        self.log(f"Столбцов с ненулевым критерием: {int(np.sum(scores > 0))} из {n_features}")

        m_grid = [m for m in sorted(set(cfg.m_grid)) if m <= n_features]
        if n_features not in m_grid:
            m_grid.append(n_features)

        rows: List[GridResult] = []
        columns_by_m: Dict[int, np.ndarray] = {}
        models: Dict[int, ApSelectionModel] = {}
        self.log("\n" + RULE)
        self.log("Обучение и распознавание")
        self.log(RULE)
        for m in m_grid:
            model = ApSelectionModel(FisherCriterion.select_columns(scores, m), self.norm)
            columns_by_m[m] = model.columns
            train_time = model.fit(xtr_scaled, ytr, max(ranks))
            usable = model.usable_ranks(ranks)
            if not usable:
                self.log(f"\nM = {m}: допустимых рангов нет, пропуск.")
                continue
            models[m] = model
            tag = "полная матрица" if m == n_features else "сокращённая матрица"
            self.log(f"\nM = {m:3d} ({tag}), обучение {len(classes)} SVD: {train_time:.4f} с")
            for r in usable:
                pred, rec_time = median_time(lambda: model.recognize(xva_scaled, r),
                                             cfg.timing_repeats)
                acc, bacc, facc = ClassificationMetrics.all(pred, yva)
                n_pred = int(len(np.unique(pred)))
                rows.append(GridResult(m, r, train_time, rec_time, acc, bacc, facc,
                                       ClassificationMetrics.online_mac(m, r, len(classes)),
                                       n_pred))
                self.log(f"    r = {r:2d}:  точность {acc * 100:6.2f}%   "
                         f"здание {bacc * 100:6.2f}%   этаж {facc * 100:6.2f}%   "
                         f"распознавание {rec_time * 1000:8.2f} мс   "
                         f"классов в ответе {n_pred:2d}")
        if not rows:
            raise RuntimeError("Не получено ни одного результата.")

        best_by_m = {}
        for m in sorted({row.m for row in rows}):
            best_by_m[m] = max((row for row in rows if row.m == m), key=lambda row: row.acc)
        full = best_by_m[n_features]
        self._summary(best_by_m, full)
        tolerances = self._tolerances(best_by_m, full, len(classes), n_features)
        degeneracy = self._degeneracy(best_by_m, models, n_features, xva_scaled, yva)
        return ApSelectionResult(scores, fisher_time, n_features,
                                 [m for m in m_grid if m in best_by_m], ranks, rows,
                                 best_by_m, columns_by_m, tolerances, degeneracy)

    def _summary(self, best_by_m: Dict[int, GridResult], full: GridResult) -> None:
        """!
        @brief Сводная таблица: лучший ранг для каждого M.
        @param best_by_m Лучшие строки.
        @param full Лучшая строка полной матрицы.
        """
        self.log("\n" + RULE)
        self.log("СВОДНАЯ ТАБЛИЦА: лучший результат для каждой размерности")
        self.log(RULE)
        self.log(f"{'M':>5s} {'r':>4s} {'точность':>10s} {'здание':>9s} {'этаж':>9s} "
                 f"{'Δ к полной':>12s} {'обучение, с':>12s} {'распозн., мс':>13s} "
                 f"{'умнож./отп.':>12s}")
        self.log("-" * 78)
        for m in sorted(best_by_m):
            row = best_by_m[m]
            delta = (row.acc - full.acc) * 100
            self.log(f"{m:5d} {row.r:4d} "
                     f"{row.acc * 100:9.2f}% "
                     f"{row.building * 100:8.2f}% "
                     f"{row.floor * 100:8.2f}% "
                     f"{delta:+11.2f} "
                     f"{row.train_time:12.4f} "
                     f"{row.rec_time * 1000:13.2f} "
                     f"{row.mac:12d}")

    def _tolerances(self, best_by_m, full, n_classes, n_features) -> List[ToleranceResult]:
        """!
        @brief Наименьшая M, у которой лучшая точность не ниже полной минус допуск.
        @details Для найденной M считаются выигрыш по числу умножений и объём
        памяти базисов (13 * r * M) относительно полной матрицы.
        @param best_by_m Лучшие строки.
        @param full Лучшая строка полной матрицы.
        @param n_classes Число классов.
        @param n_features Число признаков.
        @return Список ToleranceResult.
        """
        self.log("\n" + RULE)
        self.log("Минимальная размерность при заданном допуске на потерю точности")
        self.log(RULE)
        out = []
        for tol in self.TOLERANCES:
            fitting = [m for m in sorted(best_by_m) if best_by_m[m].acc >= full.acc - tol]
            if not fitting:
                self.log(f"  допуск {tol * 100:4.1f} п.п.: не достигнут ни при одном M")
                out.append(ToleranceResult(tol, None))
                continue
            row = best_by_m[fitting[0]]
            speedup = full.mac / row.mac
            memory = (n_classes * row.r * row.m) / (n_classes * full.r * n_features)
            self.log(f"  допуск {tol * 100:4.1f} п.п.: M = {row.m:3d}, r = {row.r:2d}, "
                     f"точность {row.acc * 100:6.2f}%, "
                     f"умножений в {speedup:5.2f} раза меньше, "
                     f"память базисов {memory * 100:5.1f}% от полной")
            out.append(ToleranceResult(tol, row, speedup, memory))
        return out

    def _degeneracy(self, best_by_m, models, n_features, xva_scaled, yva) -> Optional[DegeneracyResult]:
        """!
        @brief Проверка, не свёлся ли лучший сокращённый вариант к тривиальному ответу.
        @details Берётся сокращённая M с лучшей точностью (при равенстве —
        меньшая), распределение предсказаний сравнивается с истинным,
        считается точность ответа «всегда самый частый класс» и число
        отпечатков, где не видна ни одна из отобранных AP.
        @param best_by_m Лучшие строки.
        @param models Обученные модели по M.
        @param n_features Число признаков.
        @param xva_scaled Валидация в [0, 1].
        @param yva Метки валидации.
        @return DegeneracyResult или None.
        """
        reduced = [m for m in sorted(best_by_m) if m != n_features]
        if not reduced:
            return None
        probe_m = max(reduced, key=lambda m: (best_by_m[m].acc, -m))
        probe = best_by_m[probe_m]
        model = models[probe_m]
        pred = model.recognize(xva_scaled, probe.r)
        values, counts = np.unique(pred, return_counts=True)
        tv, tc = np.unique(yva, return_counts=True)
        majority = tc.max() / len(yva)
        empty = int(np.sum(xva_scaled[:, model.columns].sum(axis=1) == 0))

        self.log("\n" + RULE)
        self.log(f"Диагностика вырождения: M = {probe_m}, r = {probe.r}")
        self.log(RULE)
        self.log("  распределение предсказаний: "
                 + ", ".join(f"{int(v)}:{int(n)}" for v, n in zip(values, counts)))
        self.log("  распределение истинных меток: "
                 + ", ".join(f"{int(v)}:{int(n)}" for v, n in zip(tv, tc)))
        self.log(f"  точность тривиального ответа большинством: {majority * 100:.2f}%")
        self.log(f"  достигнутая точность:                      {probe.acc * 100:.2f}%")
        self.log(f"  отпечатков без единой отобранной AP: {empty} из {len(yva)}")
        if probe.acc <= majority + 1e-9:
            self.log("  ВНИМАНИЕ: результат не превосходит тривиальный ответ.")
        return DegeneracyResult(probe_m, probe.r, values, counts, tv, tc,
                                float(majority), probe.acc, empty)


@dataclass
class PrototypeScore:
    """!
    @brief Итог одного варианта распознавания по эталонам.
    """
    ## @brief Имя варианта.
    name: str
    ## @brief Время построения эталонов, с.
    train_time: float
    ## @brief Время распознавания всей валидации, с.
    recognition_time: float
    ## @brief Доля верных классов.
    accuracy: float
    ## @brief Доля верных зданий.
    building: float
    ## @brief Доля верных этажей.
    floor: float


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
    dot: "PrototypeScore"
    ## @brief Строка итогов для косинуса (эталоны единичной длины).
    cosine: "PrototypeScore"
    ## @brief Точность по классам, скалярное произведение.
    dot_per_class: np.ndarray
    ## @brief Точность по классам, косинус.
    cosine_per_class: np.ndarray


class PrototypeStudy:
    """!
    @brief Исследование: эталон класса = среднее его векторов, распознавание
    по скалярному произведению.

    @details Векторы берутся в полном представлении (520 WAP -> [0, 1] ->
    единичная энергия), как у SVD при M = 520. Для каждого класса считается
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
        @return (PrototypeScore, точность по классам).
        """
        t0 = perf_counter()
        clf.fit(xtr, ytr)
        train_time = perf_counter() - t0
        t0 = perf_counter()
        pred = clf.predict(xva)
        rec_time = perf_counter() - t0
        acc, bacc, facc = ClassificationMetrics.all(pred, yva)
        row = PrototypeScore(name, train_time, rec_time, acc, bacc, facc)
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
    @brief Всё, что даёт эксперимент.
    """
    ## @brief Отбор точек доступа и сетка M x r.
    selection: Optional[ApSelectionResult] = None
    ## @brief Результаты по эталонам (None, если отключено).
    prototypes: Optional[PrototypeResult] = None
    ## @brief Полное время, с.
    total_time: float = 0.0
    ## @brief Весь текст отчёта.
    log_lines: List[str] = field(default_factory=list)


class ExperimentRunner:
    """!
    @brief Весь эксперимент: отбор WAP по Фишеру x ранг SVD, затем эталоны.

    @details Каждая строка отчёта передаётся в log сразу, поэтому окно может
    показывать прогресс.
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
        @exception ValueError Если столбцы WAP в train и валидации не совпадают.
        """
        total_t0 = perf_counter()
        rep = self.report
        if self.train.wap_cols != self.val.wap_cols:
            raise ValueError("Состав или порядок столбцов WAP в обучающем и валидационном "
                             "файлах не совпадает. Сравнение невозможно.")
        xtr_raw, ytr = self.train.wap_matrix(), self.train.labels()
        xva_raw, yva = self.val.wap_matrix(), self.val.labels()
        classes = np.unique(ytr)

        self.log(RULE)
        self.log("UJIIndoorLoc: SVD-классификация, полная и сокращённая матрица RSSI")
        self.log(RULE)
        self.log(f"Обучающая выборка: {xtr_raw.shape[0]} измерений, {xtr_raw.shape[1]} признаков")
        self.log(f"Валидационная выборка: {xva_raw.shape[0]} измерений")
        self.log(f"Классов (здание*10 + этаж): {len(classes)} -> {list(map(int, classes))}")

        # Предобработка общая для всех веток, поэтому вынесена за пределы замеров.
        xtr_scaled, xva_scaled = self.norm.unit(xtr_raw), self.norm.unit(xva_raw)
        rep.selection = ApSelectionStudy(self.norm, self.log).run(
            xtr_scaled, ytr, xva_scaled, yva, self.cfg)

        if self.cfg.prototypes:
            pr = PrototypeStudy(self.norm, self.log).run(xtr_raw, ytr, xva_raw, yva)
            rep.prototypes = pr
            full = rep.selection.full
            self.log(f"  Δ accuracy (скалярное - полная матрица SVD, r={full.r}): "
                     f"{(pr.dot.accuracy - full.acc) * 100:+.2f} п.п.")

        rep.total_time = perf_counter() - total_t0
        self.log(f"\nОбщее время выполнения: {rep.total_time:.2f} с")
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
