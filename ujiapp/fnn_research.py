# -*- coding: utf-8 -*-
"""!
@file fnn_research.py
@brief Двухуровневая локализация: класс (здание + этаж) через
SVD-подпространства, комната внутри класса через ортогональные ядра
мультипликативного разложения (алгоритм А. Ю. Дорогова).

@details Схема:
  1. trainingData делится по людям: в каждой комнате, где измеряли двое
     и больше, измерения одного случайного человека идут в проверку;
  2. уровень 1: SVD-базис ранга r для каждого класса, класс отпечатка —
     подпространство с наибольшей энергией проекции;
  3. уровень 2: для каждого класса берутся WAP, видимые в обучении на
     этаже, вход дополняется нулями до 4^n и нормируется к единичной длине;
     для каждой комнаты (здание, этаж, SPACEID) по её измерениям строятся
     ортогональные ядра и строки H степени |k| <= d; комната отпечатка —
     комната с наибольшей энергией проекции, проекция считается по слоям.

Основные классы:
- FnnConfig — параметры;
- TrainTestSplit — деление trainingData по людям;
- FnnReport — итог эксперимента;
- RoomLocalizer — уровень 2 для одного класса;
- FnnStudy — эксперимент целиком.

Формулы разложения и ядер — в fnn_core, SVD уровня 1 — в math_core.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .data import RssiNormalizer, UjiDataset
from .fnn_core import SELECT_DEGREE, SELECT_DIRECTIONS, FactorBases, GradedIndex, OrthogonalKernels
from .math_core import SubspaceClassifier


@dataclass
class FnnConfig:
    """!
    @brief Параметры эксперимента.
    """
    ## @brief Ранг r SVD-базиса класса (уровень 1).
    rank: int = 5
    ## @brief Основание разрядов p: N — наименьшее p^n, не меньшее числа WAP класса.
    base: int = 4
    ## @brief Отбор строк H: SELECT_DEGREE (|k| <= d) или SELECT_DIRECTIONS (все k_m < t).
    selection: str = SELECT_DEGREE
    ## @brief Значение d или t.
    degree: int = 1
    ## @brief Значение вместо нуля перед разложением измерений комнаты.
    eps: float = 1e-3
    ## @brief Зерно генератора случайных чисел (выбор человека для проверки).
    seed: int = 0


class TrainTestSplit:
    """!
    @brief Деление измерений на обучение и проверку внутри каждой комнаты.
    """

    @staticmethod
    def by_user(room: np.ndarray, user: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """!
        @brief В комнате, где мерили двое и больше, измерения одного случайного
        человека идут в проверку, остальные — в обучение.
        @param room Номер комнаты каждого измерения.
        @param user USERID каждого измерения.
        @param rng Генератор случайных чисел.
        @return Булева маска обучения.
        """
        test = np.zeros(len(room), dtype=bool)
        for r in np.unique(room):
            idx = np.flatnonzero(room == r)
            users = np.unique(user[idx])
            if len(users) >= 2:
                test[idx[user[idx] == rng.choice(users)]] = True
        return ~test


@dataclass
class FnnReport:
    """!
    @brief Итог эксперимента.
    """
    ## @brief Параметры.
    cfg: FnnConfig
    ## @brief Измерений в обучении.
    n_train: int = 0
    ## @brief Измерений в проверке.
    n_test: int = 0
    ## @brief Всего комнат.
    n_rooms: int = 0
    ## @brief Комнат, измерения которых есть в проверке.
    n_test_rooms: int = 0
    ## @brief Длина входа уровня 2 (одинакова у всех классов) или 0.
    length: int = 0
    ## @brief Точность уровня 1 по классу.
    level1_acc: float = 0.0
    ## @brief Точность уровня 1 по зданию.
    level1_building: float = 0.0
    ## @brief Умножений уровня 1 на отпечаток.
    level1_mults: int = 0
    ## @brief Точность уровня 1 по классам.
    level1_per_class: Dict[int, float] = field(default_factory=dict)
    ## @brief Доля верных комнат, когда класс задан истинным.
    room_acc: float = 0.0
    ## @brief Доля отпечатков с верными классом и комнатой.
    end_to_end_acc: float = 0.0
    ## @brief Медиана расстояния до центра найденной комнаты, м (класс по уровню 1).
    median_error_m: float = 0.0
    ## @brief Точность комнаты при истинном классе по классам.
    room_per_class: Dict[int, float] = field(default_factory=dict)
    ## @brief Умножений послойной проекции на одну комнату (с квадратами).
    layered_per_room: int = 0
    ## @brief По классам: (метка, комнат, WAP, N, q, M_слои, M_прям).
    class_rows: List[Tuple[int, int, int, int, int, int, int]] = field(default_factory=list)
    ## @brief Строк H на комнату (уровень 2).
    rows_per_room: int = 0
    ## @brief Умножений прямой проекции на одну комнату: q·N + q, q — строк H.
    direct_per_room: int = 0
    ## @brief Среднее число умножений уровня 2 на отпечаток (все комнаты класса).
    level2_mults: float = 0.0
    ## @brief Среднее число умножений уровня 2 на отпечаток при прямой проекции.
    level2_direct_mults: float = 0.0
    ## @brief Наибольшее расхождение послойной и прямой проекции.
    max_check_error: float = 0.0
    ## @brief Наибольшее отклонение H·Hᵀ от единичной матрицы.
    max_orth_error: float = 0.0
    ## @brief Строки текстового отчёта.
    log_lines: List[str] = field(default_factory=list)
    ## @brief Время расчёта, с.
    total_time: float = 0.0


class RoomLocalizer:
    """!
    @brief Уровень 2 для одного класса: ядра комнат и распознавание.

    @details Признаки — WAP, видимые в обучении на этом этаже, упорядоченные
    по комнате, где их средний уровень наибольший, внутри — по убыванию
    этого уровня; вход дополняется нулями до p^n и нормируется к единичной
    длине. Для каждой комнаты хранятся ядра и отобранные строки H.
    """

    def __init__(self, z_train: np.ndarray, room_train: np.ndarray, cfg: FnnConfig):
        """!
        @brief Строит ядра комнат.
        @param z_train RSSI обучения в [0, 1] (S x 520).
        @param room_train Номер комнаты каждого измерения.
        @param cfg Параметры.
        """
        ## @brief Комнаты класса.
        self.rooms = np.unique(room_train)
        mean = np.array([z_train[room_train == q].mean(0) for q in self.rooms])
        seen = np.flatnonzero(mean.max(0) > 0)
        ## @brief Номера столбцов WAP, подаваемых на вход.
        self.columns = seen[np.lexsort((-mean[:, seen].max(0), mean[:, seen].argmax(0)))]
        ## @brief Основания разрядов входа.
        self.p = FactorBases.for_length(len(self.columns), cfg.base)
        ## @brief Номера отобранных строк H.
        self.row_ids = GradedIndex.select(self.p, cfg.selection,
                                          min(cfg.degree, GradedIndex.max_value(self.p,
                                                                                cfg.selection)))
        ## @brief Число строк H комнаты q.
        self.rank = len(self.row_ids)
        x_train = self.prepare(z_train)
        ## @brief Ядра комнат.
        self.kernels: List[OrthogonalKernels] = []
        ## @brief Первые r строк H по комнатам.
        self.bases: List[np.ndarray] = []
        for q in self.rooms:
            k = OrthogonalKernels(x_train[room_train == q], self.p, cfg.eps)
            self.kernels.append(k)
            self.bases.append(k.basis(self.row_ids))

    @property
    def length(self) -> int:
        """!
        @brief Длина входа N.
        @return prod(p).
        """
        return int(np.prod(self.p))

    def prepare(self, z: np.ndarray) -> np.ndarray:
        """!
        @brief Перевод RSSI в [0, 1] во вход уровня 2.
        @param z Матрица (S x 520).
        @return Матрица (S x N), строки единичной длины.
        """
        out = np.zeros((len(z), self.length))
        out[:, :len(self.columns)] = z[:, self.columns]
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return out / n

    def energies(self, x: np.ndarray) -> np.ndarray:
        """!
        @brief Энергии проекции на строки H комнат, проекция по слоям.
        @param x Матрица (S x N) после prepare().
        @return Матрица (S x число комнат).
        """
        return np.column_stack([(k.project(x, self.row_ids)[0] ** 2).sum(1)
                                for k in self.kernels])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """!
        @brief Комната с наибольшей энергией проекции.
        @param x Матрица (S x N) после prepare().
        @return Номера комнат.
        """
        return self.rooms[np.argmax(self.energies(x), axis=1)]

    def check(self, x: np.ndarray) -> float:
        """!
        @brief Расхождение послойной и прямой проекции на строки H.
        @param x Матрица (S x N) после prepare().
        @return Наибольшее отклонение коэффициентов.
        """
        return max(float(np.abs(k.project(x, self.row_ids)[0] - x @ h.T).max())
                   for k, h in zip(self.kernels, self.bases))

    def orthogonality(self) -> float:
        """!
        @brief Наибольшее отклонение H·Hᵀ от единичной матрицы: полная H
        первой комнаты класса и отобранные строки всех комнат.
        @return Число.
        """
        h = self.kernels[0].matrix()
        err = float(np.abs(h @ h.T - np.eye(self.length)).max())
        eye = np.eye(self.rank)
        return max([err] + [float(np.abs(b @ b.T - eye).max()) for b in self.bases])

    def layered_per_room(self) -> int:
        """!
        @brief Умножений послойной проекции на одну комнату (с квадратами).
        @return Число.
        """
        return self.kernels[0].layered_multiplications(self.row_ids)

    def cost(self) -> int:
        """!
        @brief Умножений уровня 2 на один отпечаток (все комнаты класса).
        @return R · layered_per_room().
        """
        return len(self.rooms) * self.layered_per_room()


class FnnStudy:
    """!
    @brief Эксперимент двухуровневой локализации.
    """

    def __init__(self, train: UjiDataset, cfg: FnnConfig,
                 log: Optional[Callable[[str], None]] = None):
        """!
        @brief Создаёт эксперимент.
        @param train trainingData.
        @param cfg Параметры.
        @param log Функция вывода строки отчёта.
        """
        ## @brief Данные.
        self.ds = train
        ## @brief Параметры.
        self.cfg = cfg
        self._log_cb = log
        ## @brief Отчёт.
        self.report = FnnReport(cfg)

    def log(self, line: str = "") -> None:
        """!
        @brief Строка отчёта.
        @param line Текст.
        """
        self.report.log_lines.append(line)
        if self._log_cb is not None:
            self._log_cb(line)

    def run(self) -> FnnReport:
        """!
        @brief Выполняет эксперимент.
        @return FnnReport.
        """
        t0 = perf_counter()
        cfg, ds, rep = self.cfg, self.ds, self.report
        if cfg.rank < 1:
            raise ValueError("Ранг r должен быть не меньше 1")
        if cfg.base < 2:
            raise ValueError("Основание p должно быть не меньше 2")
        if cfg.selection not in (SELECT_DEGREE, SELECT_DIRECTIONS):
            raise ValueError(f"Неизвестный отбор строк: {cfg.selection}")
        if cfg.degree < (0 if cfg.selection == SELECT_DEGREE else 1):
            raise ValueError("d должно быть не меньше 0, t — не меньше 1")
        space_col = ds.meta_column("SPACEID")
        user_col = ds.meta_column("USERID")
        if space_col is None or user_col is None:
            raise ValueError("В данных нет столбца SPACEID или USERID")
        cls = ds.labels()
        room = cls * 1000 + ds.df[space_col].to_numpy().astype(int)
        xy = np.column_stack(ds.coords(ds.df.index.to_numpy()))
        norm = RssiNormalizer()
        z = norm.unit(ds.wap_matrix())
        xn = norm.normalize_rows(z)

        train = TrainTestSplit.by_user(room, ds.df[user_col].to_numpy(),
                                       np.random.default_rng(cfg.seed))
        test = ~train
        if not test.any():
            raise ValueError("Проверочная выборка пуста: в комнатах нет второго человека")
        rep.n_train, rep.n_test = int(train.sum()), int(test.sum())
        rep.n_rooms = len(np.unique(room))
        rep.n_test_rooms = len(np.unique(room[test]))

        pred_cls = self._level1(xn, cls, train, test)

        localizers: Dict[int, RoomLocalizer] = {}
        for c in np.unique(cls):
            m = train & (cls == c)
            loc = RoomLocalizer(z[m], room[m], cfg)
            localizers[int(c)] = loc
            rep.class_rows.append((int(c), len(loc.rooms), len(loc.columns), loc.length,
                                   loc.rank, loc.layered_per_room(),
                                   OrthogonalKernels.direct_multiplications(loc.rank,
                                                                            loc.length)))
            rep.max_orth_error = max(rep.max_orth_error, loc.orthogonality())
        lengths = {loc.length for loc in localizers.values()}
        rep.length = lengths.pop() if len(lengths) == 1 else 0
        rep.rows_per_room = next(iter(localizers.values())).rank

        self._level2(localizers, z, cls, room, pred_cls, np.flatnonzero(test), train, xy)
        rep.total_time = perf_counter() - t0
        self._write_report()
        return rep

    def _level1(self, xn: np.ndarray, cls: np.ndarray, train: np.ndarray,
                test: np.ndarray) -> np.ndarray:
        """!
        @brief Уровень 1: класс через SVD-подпространства ранга r.
        @param xn Нормированные отпечатки (S x 520).
        @param cls Класс каждого измерения.
        @param train Маска обучения.
        @param test Маска проверки.
        @return Предсказанный класс для каждого измерения проверки.
        """
        rep, r = self.report, self.cfg.rank
        clf = SubspaceClassifier().fit_labeled(xn[train], cls[train], r)
        pred = clf.predict_shared(xn[test], r)
        true = cls[test]
        rep.level1_acc = float((pred == true).mean())
        rep.level1_building = float((pred // 10 == true // 10).mean())
        rep.level1_mults = int(xn.shape[1] * r * len(clf.classes))
        rep.level1_per_class = {int(c): float((pred[true == c] == c).mean())
                                for c in np.unique(true)}
        return pred

    def _level2(self, localizers: Dict[int, RoomLocalizer], z: np.ndarray, cls: np.ndarray,
                room: np.ndarray, pred_cls: np.ndarray, test_idx: np.ndarray,
                train: np.ndarray, xy: np.ndarray) -> None:
        """!
        @brief Уровень 2 на всей проверке: точности, ошибка в метрах, умножения.
        @param localizers Уровень 2 по классам.
        @param z RSSI в [0, 1].
        @param cls Класс каждого измерения.
        @param room Комната каждого измерения.
        @param pred_cls Класс уровня 1 для измерений проверки.
        @param test_idx Номера измерений проверки.
        @param train Маска обучения.
        @param xy Координаты измерений.
        """
        rep = self.report
        true_cls, true_room = cls[test_idx], room[test_idx]
        given = np.zeros(len(test_idx), dtype=int)
        e2e = np.zeros(len(test_idx), dtype=int)
        mults = direct = 0.0
        for c, loc in localizers.items():
            sel = true_cls == c
            if sel.any():
                x = loc.prepare(z[test_idx[sel]])
                given[sel] = loc.predict(x)
                rep.max_check_error = max(rep.max_check_error, loc.check(x))
                rep.room_per_class[c] = float((given[sel] == true_room[sel]).mean())
            sel = pred_cls == c
            if sel.any():
                e2e[sel] = loc.predict(loc.prepare(z[test_idx[sel]]))
                mults += loc.cost() * sel.sum()
                direct += len(loc.rooms) * OrthogonalKernels.direct_multiplications(
                    loc.rank, loc.length) * sel.sum()
        centers = {int(q): xy[train & (room == q)].mean(0) for q in np.unique(room[train])}
        dist = np.linalg.norm(np.array([centers[int(q)] for q in e2e]) - xy[test_idx], axis=1)
        loc0 = next(iter(localizers.values()))
        rep.room_acc = float((given == true_room).mean())
        rep.end_to_end_acc = float((e2e == true_room).mean())
        rep.median_error_m = float(np.median(dist))
        rep.level2_mults = mults / len(test_idx)
        rep.level2_direct_mults = direct / len(test_idx)
        rep.layered_per_room = loc0.layered_per_room()
        rep.direct_per_room = OrthogonalKernels.direct_multiplications(loc0.rank, loc0.length)

    def _write_report(self) -> None:
        """!
        @brief Текстовый отчёт: параметры, выборка, классы, доли верных решений, умножения.
        """
        rep, cfg = self.report, self.cfg
        sel = f"Отбор строк H, {cfg.selection}"
        lines = [
            "Параметры",
            f"  Ранг подпространства класса      {cfg.rank:>8d}",
            f"  Основание разрядов               {cfg.base:>8d}",
            f"  {sel:<33s}{cfg.degree:>8d}",
            "",
            "Выборка",
            f"  Измерений в обучении             {rep.n_train:>8d}",
            f"  Измерений в проверке             {rep.n_test:>8d}",
            f"  Комнат всего                     {rep.n_rooms:>8d}",
            f"  Комнат в проверке                {rep.n_test_rooms:>8d}",
            "",
            "Классы",
            f"  {'здание/этаж':>11s} {'комнат':>7s} {'WAP':>5s} {'длина':>6s} {'строк H':>8s} "
            f"{'класс, %':>9s} {'комната, %':>11s}",
        ]
        for c, rooms, wap, n, q, ml, md in rep.class_rows:
            a1 = 100 * rep.level1_per_class.get(c, float("nan"))
            a2 = 100 * rep.room_per_class.get(c, float("nan"))
            lines.append(f"  {c // 10:>9d}/{c % 10:<1d} {rooms:>7d} {wap:>5d} {n:>6d} {q:>8d} "
                         f"{a1:>9.1f} {a2:>11.1f}")
        lines += [
            "",
            "Доля верных решений, %",
            f"  Здание                           {100 * rep.level1_building:>8.1f}",
            f"  Класс (здание и этаж)            {100 * rep.level1_acc:>8.1f}",
            f"  Комната при верном классе        {100 * rep.room_acc:>8.1f}",
            f"  Комната при найденном классе     {100 * rep.end_to_end_acc:>8.1f}",
            "",
            f"Медианная ошибка, м                {rep.median_error_m:>8.1f}",
            "",
            "Умножений на одно измерение",
            f"  Поиск класса                     {rep.level1_mults:>8d}",
            f"  Поиск комнаты, по слоям          {rep.level2_mults:>8.0f}",
            f"  Поиск комнаты, напрямую          {rep.level2_direct_mults:>8.0f}",
            "",
            f"Время расчёта, с                   {rep.total_time:>8.1f}",
        ]
        for line in lines:
            self.log(line)
