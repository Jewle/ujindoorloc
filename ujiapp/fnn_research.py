# -*- coding: utf-8 -*-
"""!
@file fnn_research.py
@brief Двухуровневая локализация: класс (здание + этаж) через
SVD-подпространства, комната внутри класса через ортогональные ядра
мультипликативного разложения (алгоритм А. Ю. Дорогова).

@details Схема:
  1. trainingData делится на обучающую и проверочную части: по людям
     (в каждой комнате измерения одного человека уходят в проверку) или
     случайно внутри каждой комнаты;
  2. уровень 1: SVD-базис ранга r для каждого класса, класс отпечатка —
     подпространство с наибольшей энергией проекции;
  3. уровень 2: для каждого класса берутся WAP, видимые в обучении на
     этаже, вход дополняется нулями до 4^n и нормируется к единичной длине;
     для каждой комнаты (здание, этаж, SPACEID) по её измерениям строятся
     ортогональные ядра и строки H степени не выше d; комната отпечатка —
     комната с наибольшей энергией проекции, проекция считается послойно;
  4. для сравнения: SVD измерений комнаты того же ранга, средний эталон
     комнаты, ближайший сосед.

Основные классы:
- FnnConfig — параметры;
- TrainTestSplit — деление trainingData;
- MethodResult — итог одного метода уровня 2;
- DegreeRow — точность ядер и SVD комнаты при степени d;
- FnnReport — итог эксперимента;
- RoomLocalizer — уровень 2 для одного класса;
- CheckResult, FnnSystem — проверка одного отпечатка обученной системой;
- FnnStudy — эксперимент целиком.

Формулы разложения и ядер — в fnn_core, SVD уровня 1 — в math_core.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .data import RssiNormalizer, UjiDataset
from .fnn_core import (NORM_LEN, NORM_SUM, FactorBases, GradedIndex, OrthogonalKernels,
                       ProjectionEnergy, RoomBases)
from .math_core import SubspaceClassifier

## @brief Метод «ортогональные ядра, строки H».
KERNELS = "A. Ядра Дорогова (H)"
## @brief Метод «SVD измерений комнаты».
SVD = "B. SVD комнаты"
## @brief Метод «средний эталон комнаты».
MEAN = "C. Средний эталон"
## @brief Метод «ближайший сосед».
NN = "D. Ближайший сосед"
## @brief Методы уровня 2 по порядку.
METHODS = (KERNELS, SVD, MEAN, NN)
## @brief Подписи нормировок ядер.
NORM_TITLES = {NORM_LEN: "длина 1", NORM_SUM: "сумма 1"}


@dataclass
class FnnConfig:
    """!
    @brief Параметры эксперимента.
    """
    ## @brief Ранг SVD уровня 1.
    rank: int = 5
    ## @brief Степень d: строки H с |k| <= d.
    degree: int = 1
    ## @brief Нормировка ядер разложения: NORM_LEN или NORM_SUM.
    kernel_norm: str = NORM_LEN
    ## @brief Деление: "user" — по людям, "random" — случайно в комнате.
    split: str = "user"
    ## @brief Доля обучения при случайном делении.
    train_share: float = 0.7
    ## @brief Значение вместо нуля перед разложением измерений комнаты.
    eps: float = 1e-3
    ## @brief Зерно генератора случайных чисел.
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

    @staticmethod
    def random(room: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
        """!
        @brief В каждой комнате доля share измерений — обучение, остальные — проверка.
        @param room Номер комнаты каждого измерения.
        @param share Доля обучения.
        @param rng Генератор случайных чисел.
        @return Булева маска обучения.
        """
        train = np.zeros(len(room), dtype=bool)
        for r in np.unique(room):
            idx = np.flatnonzero(room == r)
            rng.shuffle(idx)
            train[idx[:max(1, int(round(share * len(idx))))]] = True
        return train


@dataclass
class MethodResult:
    """!
    @brief Итог одного метода уровня 2.
    """
    ## @brief Название.
    name: str
    ## @brief Строк базиса комнаты (для 1-NN — 0).
    rank: int
    ## @brief Доля верных комнат, когда класс задан верно.
    acc_given_class: float
    ## @brief Доля верных комнат после уровня 1 (класс и комната верны).
    acc_end_to_end: float
    ## @brief Медиана расстояния до центра выбранной комнаты, м (после уровня 1).
    median_error_m: float
    ## @brief Среднее число умножений уровня 2 на отпечаток (для 1-NN — S·N).
    multiplications: float
    ## @brief Время уровня 2 на отпечаток, мкс.
    time_us: float
    ## @brief Точность при верном классе по каждому классу.
    per_class: Dict[int, float] = field(default_factory=dict)


@dataclass
class DegreeRow:
    """!
    @brief Точность ядер и SVD комнаты при одной степени d (класс задан верно).
    """
    ## @brief Степень d.
    degree: int
    ## @brief Число строк r(d).
    rank: int
    ## @brief Точность строк H.
    acc_kernels: float
    ## @brief Точность SVD комнаты того же ранга.
    acc_svd: float
    ## @brief Умножений послойной проекции на одну комнату.
    layered: int
    ## @brief Умножений прямой проекции на одну комнату: r·N + r.
    direct: int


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
    ## @brief Медиана расстояния от измерения проверки до центра его комнаты, м.
    room_radius_m: float = 0.0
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
    ## @brief Итоги методов уровня 2.
    methods: List[MethodResult] = field(default_factory=list)
    ## @brief Точность по степеням d.
    degrees: List[DegreeRow] = field(default_factory=list)
    ## @brief Наибольшее расхождение послойной и прямой проекции.
    max_check_error: float = 0.0
    ## @brief Наибольшее отклонение H·Hᵀ от единичной матрицы.
    max_orth_error: float = 0.0
    ## @brief Обученная система для проверки отдельных отпечатков.
    system: Optional["FnnSystem"] = None
    ## @brief Строки текстового отчёта.
    log_lines: List[str] = field(default_factory=list)
    ## @brief Время расчёта, с.
    total_time: float = 0.0


class RoomLocalizer:
    """!
    @brief Уровень 2 для одного класса: базисы комнат и распознавание.

    @details Признаки — WAP, видимые в обучении на этом этаже, упорядоченные
    по комнате, где их средний уровень наибольший, внутри — по убыванию
    этого уровня; вход дополняется нулями до 4^n и нормируется к единичной
    длине. Для каждой комнаты хранятся ядра, строки H степени до max_degree,
    SVD-базис того же наибольшего ранга и средний эталон.
    """

    def __init__(self, z_train: np.ndarray, room_train: np.ndarray, cfg: FnnConfig):
        """!
        @brief Строит базисы комнат.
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
        self.p = FactorBases.for_length(len(self.columns))
        ## @brief Наибольшая степень d, для которой r(d) = C(d+n, n).
        self.max_degree = min(3, min(self.p) - 1)
        ## @brief Степень d метода KERNELS.
        self.degree = min(cfg.degree, self.max_degree)
        ## @brief Обучающие векторы входа.
        self.x_train = self.prepare(z_train)
        ## @brief Комната каждого обучающего вектора.
        self.room_train = room_train
        ## @brief Ядра комнат.
        self.kernels: List[OrthogonalKernels] = []
        ## @brief Строки H степени до max_degree по комнатам.
        self.h_rows: List[np.ndarray] = []
        ## @brief SVD-базисы комнат наибольшего ранга.
        self.svd_rows: List[np.ndarray] = []
        ## @brief Средние эталоны комнат (1 x N).
        self.templates: List[np.ndarray] = []
        rmax = GradedIndex.count(self.max_degree, self.p)
        for q in self.rooms:
            x = self.x_train[room_train == q]
            k = OrthogonalKernels(x, self.p, cfg.kernel_norm, cfg.eps)
            self.kernels.append(k)
            self.h_rows.append(k.basis(self.max_degree))
            self.svd_rows.append(RoomBases.svd(x, rmax))
            self.templates.append(RoomBases.mean_template(x))

    @property
    def length(self) -> int:
        """!
        @brief Длина входа N.
        @return prod(p).
        """
        return int(np.prod(self.p))

    def rank(self, d: int) -> int:
        """!
        @brief Число строк r(d).
        @param d Степень.
        @return r(d).
        """
        return GradedIndex.count(d, self.p)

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

    def bases(self, name: str, d: int) -> List[np.ndarray]:
        """!
        @brief Базисы комнат метода при степени d.
        @param name KERNELS, SVD или MEAN.
        @param d Степень.
        @return Список матриц (r x N).
        """
        r = self.rank(d)
        if name == KERNELS:
            return [h[:r] for h in self.h_rows]
        if name == SVD:
            return [s[:r] for s in self.svd_rows]
        return self.templates

    def energies_layered(self, x: np.ndarray) -> np.ndarray:
        """!
        @brief Энергии проекции на строки H степени degree, проекция по слоям.
        @param x Матрица (S x N) после prepare().
        @return Матрица (S x число комнат).
        """
        return np.column_stack([ProjectionEnergy.from_coefficients(k.project(x, self.degree)[0])
                                for k in self.kernels])

    def predict(self, name: str, x: np.ndarray, d: Optional[int] = None) -> np.ndarray:
        """!
        @brief Комната для подготовленных входов.
        @param name Метод из METHODS.
        @param x Матрица (S x N) после prepare().
        @param d Степень для KERNELS и SVD; None — degree, KERNELS по слоям.
        @return Номера комнат.
        """
        if name == NN:
            return self.room_train[np.argmax(x @ self.x_train.T, axis=1)]
        if name == KERNELS and d is None:
            e = self.energies_layered(x)
        else:
            e = ProjectionEnergy.energies(x, self.bases(name, self.degree if d is None else d))
        return self.rooms[np.argmax(e, axis=1)]

    def check(self, x: np.ndarray) -> float:
        """!
        @brief Расхождение послойной и прямой проекции на строки H.
        @param x Матрица (S x N) после prepare().
        @return Наибольшее отклонение коэффициентов.
        """
        r = self.rank(self.degree)
        err = 0.0
        for k, h in zip(self.kernels, self.h_rows):
            c = k.project(x, self.degree)[0]
            err = max(err, float(np.abs(c - x @ h[:r].T).max()))
        return err

    def orthogonality(self) -> float:
        """!
        @brief Наибольшее отклонение H·Hᵀ от единичной матрицы по комнатам.
        @return Число.
        """
        eye = np.eye(self.length)
        return max(float(np.abs(h @ h.T - eye).max())
                   for h in (k.matrix() for k in self.kernels))

    def rank_used(self, name: str) -> int:
        """!
        @brief Наибольшее число строк базиса комнаты у метода.
        @param name Метод.
        @return r (для SVD не больше числа измерений комнаты; для 1-NN — 0).
        """
        if name == NN:
            return 0
        return max(len(b) for b in self.bases(name, self.degree))

    def cost(self, name: str) -> int:
        """!
        @brief Умножений уровня 2 на один отпечаток (все комнаты класса).
        @param name Метод.
        @return KERNELS: R·(послойная проекция + r); SVD: Σ(r_i·N + r_i);
        MEAN: R·N; NN: S·N.
        """
        if name == NN:
            return int(self.x_train.size)
        if name == KERNELS:
            return len(self.kernels) * self.kernels[0].layered_multiplications(self.degree)
        if name == MEAN:
            return len(self.rooms) * self.length
        return sum(OrthogonalKernels.direct_multiplications(len(b), self.length)
                   for b in self.bases(SVD, self.degree))


@dataclass
class CheckResult:
    """!
    @brief Итог проверки одного отпечатка.
    """
    ## @brief Номер записи в trainingData.
    row: int
    ## @brief Метод уровня 2.
    method: str
    ## @brief Истинный класс.
    true_class: int
    ## @brief Класс по уровню 1.
    pred_class: int
    ## @brief Истинная комната (класс·1000 + SPACEID).
    true_room: int
    ## @brief Комната по уровню 2 в классе уровня 1.
    pred_room: int
    ## @brief Истинная точка (LONGITUDE, LATITUDE), м.
    true_xy: np.ndarray
    ## @brief Оценка: центр комнаты pred_room, м.
    est_xy: np.ndarray
    ## @brief Расстояние между истинной точкой и оценкой, м.
    error_m: float


class FnnSystem:
    """!
    @brief Обученная двухуровневая система: проверка отдельных отпечатков
    проверочной выборки.

    @details Класс берётся по уровню 1 (SVD), комната — по уровню 2 этого
    класса, оценка положения — центр выбранной комнаты по обучающим
    измерениям.
    """

    def __init__(self, z: np.ndarray, cls: np.ndarray, room: np.ndarray, xy: np.ndarray,
                 test_idx: np.ndarray, pred_cls: np.ndarray,
                 localizers: Dict[int, RoomLocalizer], centers: Dict[int, np.ndarray]):
        """!
        @brief Сохраняет обученную систему.
        @param z RSSI в [0, 1] всех измерений.
        @param cls Класс каждого измерения.
        @param room Комната каждого измерения.
        @param xy Координаты измерений, м.
        @param test_idx Номера записей проверки.
        @param pred_cls Класс уровня 1 для записей test_idx.
        @param localizers Уровень 2 по классам.
        @param centers Центр каждой комнаты по обучению.
        """
        self._z, self._cls, self._room, self._xy = z, cls, room, xy
        self._pred = dict(zip(test_idx.tolist(), pred_cls.tolist()))
        self._loc, self._centers = localizers, centers
        ## @brief Названия методов уровня 2.
        self.methods = list(METHODS)
        ## @brief Классы, у которых есть записи проверки.
        self.classes = sorted({int(c) for c in cls[test_idx]})
        self._test_idx = test_idx

    def test_rows(self, c: int) -> List[int]:
        """!
        @brief Записи проверки истинного класса c.
        @param c Метка класса.
        @return Номера записей по возрастанию.
        """
        return sorted(int(i) for i in self._test_idx[self._cls[self._test_idx] == c])

    def class_extent(self, c: int) -> Tuple[float, float, float, float]:
        """!
        @brief Границы координат всех измерений класса.
        @param c Метка класса.
        @return (x_min, x_max, y_min, y_max), м.
        """
        p = self._xy[self._cls == c]
        return (float(p[:, 0].min()), float(p[:, 0].max()),
                float(p[:, 1].min()), float(p[:, 1].max()))

    def room_centers(self, c: int) -> np.ndarray:
        """!
        @brief Центры комнат класса по обучению.
        @param c Метка класса.
        @return Матрица (R x 2), м.
        """
        return np.array([self._centers[int(q)] for q in self._loc[c].rooms])

    def check(self, row: int, method: str) -> CheckResult:
        """!
        @brief Локализация одной записи проверки.
        @param row Номер записи в trainingData.
        @param method Метод уровня 2.
        @return CheckResult.
        """
        pc = int(self._pred[row])
        loc = self._loc[pc]
        q = int(loc.predict(method, loc.prepare(self._z[row:row + 1]))[0])
        est = np.asarray(self._centers[q], dtype=float)
        true = self._xy[row].astype(float)
        return CheckResult(row=row, method=method, true_class=int(self._cls[row]),
                           pred_class=pc, true_room=int(self._room[row]), pred_room=q,
                           true_xy=true, est_xy=est,
                           error_m=float(np.linalg.norm(est - true)))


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
        if cfg.kernel_norm not in NORM_TITLES:
            raise ValueError(f"Неизвестная нормировка ядер: {cfg.kernel_norm}")
        rng = np.random.default_rng(cfg.seed)
        space_col = ds.meta_column("SPACEID")
        if space_col is None:
            raise ValueError("В данных нет столбца SPACEID")
        cls = ds.labels()
        room = cls * 1000 + ds.df[space_col].to_numpy().astype(int)
        xy = np.column_stack(ds.coords(ds.df.index.to_numpy()))
        norm = RssiNormalizer()
        z = norm.unit(ds.wap_matrix())
        xn = norm.normalize_rows(z)

        user_col = ds.meta_column("USERID")
        split = cfg.split
        if split == "user" and user_col is None:
            self.log("Столбца USERID нет, деление случайное.")
            split = "random"
        if split == "user":
            train = TrainTestSplit.by_user(room, ds.df[user_col].to_numpy(), rng)
            split_text = "по людям (в комнате измерения одного человека — проверка)"
        else:
            train = TrainTestSplit.random(room, cfg.train_share, rng)
            split_text = f"случайно в каждой комнате, обучение {cfg.train_share:.0%}"
        test = ~train
        if not test.any():
            raise ValueError("Проверочная выборка пуста: в комнатах нет второго человека")
        rep.n_train, rep.n_test = int(train.sum()), int(test.sum())
        rep.n_rooms = len(np.unique(room))
        rep.n_test_rooms = len(np.unique(room[test]))
        self.log("Двухуровневая локализация: класс через SVD, комната через ядра БНС")
        self.log(f"Деление: {split_text}")
        self.log(f"  обучение {rep.n_train}, проверка {rep.n_test}, "
                 f"комнат {rep.n_rooms}, из них в проверке {rep.n_test_rooms}")
        centers = {int(q): xy[train & (room == q)].mean(0) for q in np.unique(room[train])}
        own = np.linalg.norm(np.array([centers[int(q)] for q in room[test]]) - xy[test], axis=1)
        rep.room_radius_m = float(np.median(own))
        self.log(f"  до центра своей комнаты (медиана) {rep.room_radius_m:.1f} м")

        pred_cls = self._level1(xn, cls, train, test)

        self.log("")
        self.log(f"Уровень 2: комната внутри класса, ядра нормированы: "
                 f"{NORM_TITLES[cfg.kernel_norm]}, нули → {cfg.eps:g}")
        localizers: Dict[int, RoomLocalizer] = {}
        for c in np.unique(cls):
            m = train & (cls == c)
            loc = RoomLocalizer(z[m], room[m], cfg)
            localizers[int(c)] = loc
            rep.max_orth_error = max(rep.max_orth_error, loc.orthogonality())
            self.log(f"  класс {c // 10}/{c % 10}: комнат {len(loc.rooms)}, "
                     f"WAP {len(loc.columns)}, вход {loc.length} = {'·'.join(map(str, loc.p))}")
        lengths = {loc.length for loc in localizers.values()}
        rep.length = lengths.pop() if len(lengths) == 1 else 0
        loc0 = next(iter(localizers.values()))
        d = loc0.degree
        self.log(f"  степень d = {d}: строк H на комнату r = {loc0.rank(d)}")

        test_idx = np.flatnonzero(test)
        self.log("")
        head = (f"{'Метод уровня 2':22s} {'r':>3s} {'A_кл, %':>8s} {'A_скв, %':>9s} "
                f"{'d_мед, м':>9s} {'M':>8s} {'t, мкс':>8s}")
        self.log(head)
        self.log("-" * len(head))
        for name in METHODS:
            res = self._method(name, localizers, z, cls, room, pred_cls, test_idx, xy, centers)
            rep.methods.append(res)
            m_txt = "—" if name == NN else f"{res.multiplications:.0f}"
            r_txt = "—" if name == NN else str(res.rank)
            self.log(f"{name:22s} {r_txt:>3s} {100 * res.acc_given_class:8.1f} "
                     f"{100 * res.acc_end_to_end:9.1f} {res.median_error_m:9.1f} "
                     f"{m_txt:>8s} {res.time_us:8.1f}")

        self._degrees(localizers, z, cls, room, test_idx)

        self.log("")
        self.log("Обозначения (по проверочной выборке J):")
        self.log("  r      — строк базиса комнаты (для SVD — не больше числа")
        self.log("           измерений комнаты);")
        self.log("  A_кл   — доля отпечатков с верной комнатой, когда класс")
        self.log("           (здание+этаж) задан истинным;")
        self.log("  A_скв  — доля отпечатков, у которых уровень 1 (SVD) дал верный класс")
        self.log("           и уровень 2 дал верную комнату;")
        self.log("  d_мед  — медиана расстояния от точки измерения до центра выбранной")
        self.log("           комнаты (класс по уровню 1);")
        self.log("  M      — среднее число умножений уровня 2 на один отпечаток по всем")
        self.log("           комнатам класса; для ядер — послойная проекция (БНС);")
        self.log("  t      — время уровня 2 на один отпечаток, мкс.")
        self.log("")
        self.log(f"Проверка: послойная проекция = прямое умножение на строки H, "
                 f"расхождение не больше {rep.max_check_error:.1e}")
        self.log(f"Проверка: H·Hᵀ = I, отклонение не больше {rep.max_orth_error:.1e}")
        rep.system = FnnSystem(z, cls, room, xy, test_idx, pred_cls, localizers, centers)
        rep.total_time = perf_counter() - t0
        self.log(f"Время расчёта {rep.total_time:.1f} с")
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
        self.log("")
        self.log(f"Уровень 1: класс (здание+этаж) через SVD, r = {r}, все {xn.shape[1]} WAP")
        self.log(f"  класс верно {100 * rep.level1_acc:.2f} %, здание "
                 f"{100 * rep.level1_building:.2f} %, умножений {rep.level1_mults}")
        return pred

    def _method(self, name: str, localizers: Dict[int, RoomLocalizer], z: np.ndarray,
                cls: np.ndarray, room: np.ndarray, pred_cls: np.ndarray,
                test_idx: np.ndarray, xy: np.ndarray,
                centers: Dict[int, np.ndarray]) -> MethodResult:
        """!
        @brief Один метод уровня 2 на всей проверке.
        @param name Метод.
        @param localizers Уровень 2 по классам.
        @param z RSSI в [0, 1].
        @param cls Класс каждого измерения.
        @param room Комната каждого измерения.
        @param pred_cls Класс уровня 1 для измерений проверки.
        @param test_idx Номера измерений проверки.
        @param xy Координаты измерений.
        @param centers Центр каждой комнаты по обучению.
        @return MethodResult.
        """
        true_cls, true_room = cls[test_idx], room[test_idx]
        given = np.zeros(len(test_idx), dtype=int)
        e2e = np.zeros(len(test_idx), dtype=int)
        mults = 0.0
        elapsed = 0.0
        per_class = {}
        for c, loc in localizers.items():
            sel = true_cls == c
            if sel.any():
                x = loc.prepare(z[test_idx[sel]])
                t = perf_counter()
                given[sel] = loc.predict(name, x)
                elapsed += perf_counter() - t
                if name == KERNELS:
                    self.report.max_check_error = max(self.report.max_check_error,
                                                      loc.check(x))
                per_class[c] = float((given[sel] == true_room[sel]).mean())
            sel = pred_cls == c
            if sel.any():
                e2e[sel] = loc.predict(name, loc.prepare(z[test_idx[sel]]))
                mults += loc.cost(name) * sel.sum()
        n = len(test_idx)
        dist = np.linalg.norm(np.array([centers[int(q)] for q in e2e]) - xy[test_idx], axis=1)
        rank = max(loc.rank_used(name) for loc in localizers.values())
        return MethodResult(name=name, rank=rank,
                            acc_given_class=float((given == true_room).mean()),
                            acc_end_to_end=float((e2e == true_room).mean()),
                            median_error_m=float(np.median(dist)),
                            multiplications=mults / n, time_us=1e6 * elapsed / n,
                            per_class=per_class)

    def _degrees(self, localizers: Dict[int, RoomLocalizer], z: np.ndarray,
                 cls: np.ndarray, room: np.ndarray, test_idx: np.ndarray) -> None:
        """!
        @brief Точность строк H и SVD комнаты при d = 0 … max_degree (класс задан верно).
        @param localizers Уровень 2 по классам.
        @param z RSSI в [0, 1].
        @param cls Класс каждого измерения.
        @param room Комната каждого измерения.
        @param test_idx Номера измерений проверки.
        """
        rep = self.report
        true_cls, true_room = cls[test_idx], room[test_idx]
        dmax = min(loc.max_degree for loc in localizers.values())
        loc0 = next(iter(localizers.values()))
        self.log("")
        self.log("Степень d (класс задан истинным): строки H и SVD комнаты того же ранга")
        head = (f"{'d':>2s} {'r':>3s} {'H, %':>7s} {'SVD, %':>7s} "
                f"{'M_слои':>7s} {'M_прям':>7s}")
        self.log(head)
        self.log("-" * len(head))
        for d in range(dmax + 1):
            ok_h = ok_s = 0
            for c, loc in localizers.items():
                sel = true_cls == c
                if sel.any():
                    x = loc.prepare(z[test_idx[sel]])
                    ok_h += int((loc.predict(KERNELS, x, d) == true_room[sel]).sum())
                    ok_s += int((loc.predict(SVD, x, d) == true_room[sel]).sum())
            n = len(test_idx)
            r = loc0.rank(d)
            row = DegreeRow(degree=d, rank=r, acc_kernels=ok_h / n, acc_svd=ok_s / n,
                            layered=loc0.kernels[0].layered_multiplications(d),
                            direct=OrthogonalKernels.direct_multiplications(r, loc0.length))
            rep.degrees.append(row)
            self.log(f"{d:2d} {r:3d} {100 * row.acc_kernels:7.1f} {100 * row.acc_svd:7.1f} "
                     f"{row.layered:7d} {row.direct:7d}")
        self.log("M_слои, M_прям — умножений на одну комнату: послойная проекция")
        self.log(f"(БНС) и прямое умножение на r строк длины {loc0.length} (r·N + r).")
