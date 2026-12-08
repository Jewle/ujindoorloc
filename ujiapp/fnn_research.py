# -*- coding: utf-8 -*-
"""!
@file fnn_research.py
@brief Двухуровневая локализация: класс (здание + этаж) через SVD-подпространства,
зона из соседних комнат внутри класса через быструю нейронную сеть (БНС).

@details Схема:
  1. trainingData делится на обучающую и проверочную части: по людям
     (в каждой комнате измерения одного человека уходят в проверку) или
     случайно внутри каждой комнаты;
  2. комнаты каждого класса объединяются в зоны по координатам центров;
  3. уровень 1: SVD-базис ранга r для каждого класса, класс отпечатка —
     подпространство с наибольшей энергией проекции;
  4. уровень 2: для каждого класса берутся WAP, видимые на этаже, вход
     дополняется нулями до 4^k; модели зон раскладываются на сомножители и
     становятся ядрами пирамидальной БНС с выходом на каждую модель; зона
     отпечатка — выход с наибольшим значением;
  5. варианты моделей зон: средний эталон, медиана сомножителей отдельных
     измерений, несколько эталонов на зону; для сравнения — 1-NN.

Основные классы:
- FnnConfig — параметры;
- TrainTestSplit — деление trainingData;
- VariantResult — итог одного варианта уровня 2;
- FnnReport — итог эксперимента;
- FloorLocalizer — уровень 2 для одного класса;
- CheckResult, FnnSystem — проверка одного отпечатка обученной системой;
- FnnStudy — эксперимент целиком.

Формулы разложения и БНС — в fnn_core, SVD — в math_core.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .data import RssiNormalizer, UjiDataset
from .fnn_core import (CosineKMeans, FactorBases, MultiplicativeDecomposition,
                       PyramidFnn, RoomZoning)
from .math_core import SubspaceClassifier

## @brief Название варианта «средний эталон зоны».
MEAN = "A. Средний эталон"
## @brief Название варианта «медиана сомножителей».
MEDIAN = "B. Медиана сомножителей"
## @brief Название варианта «ближайший сосед».
NN = "D. Ближайший сосед"


@dataclass
class FnnConfig:
    """!
    @brief Параметры эксперимента.
    """
    ## @brief Комнат в зоне (1 — каждая комната отдельно).
    rooms_per_zone: int = 4
    ## @brief Ранг SVD уровня 1.
    rank: int = 5
    ## @brief Деление: "user" — по людям, "random" — случайно в комнате.
    split: str = "user"
    ## @brief Доля обучения при случайном делении.
    train_share: float = 0.7
    ## @brief Эталонов на зону в варианте с несколькими эталонами (1 — вариант выключен).
    templates_per_zone: int = 2
    ## @brief Значение вместо нуля перед разложением отдельных измерений.
    eps: float = 1e-3
    ## @brief Зерно генератора случайных чисел.
    seed: int = 0

    def multi_name(self) -> str:
        """!
        @brief Название варианта с несколькими эталонами на зону.
        @return Строка.
        """
        return f"C. Эталонов на зону: {self.templates_per_zone}"

    def variant_names(self) -> List[str]:
        """!
        @brief Названия вариантов уровня 2 по порядку.
        @return Список строк.
        """
        names = [MEAN, MEDIAN]
        if self.templates_per_zone > 1:
            names.append(self.multi_name())
        return names + [NN]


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
class VariantResult:
    """!
    @brief Итог одного варианта уровня 2.
    """
    ## @brief Название.
    name: str
    ## @brief Доля верных зон, когда класс задан верно.
    acc_given_class: float
    ## @brief Доля верных зон после уровня 1 (класс и зона верны).
    acc_end_to_end: float
    ## @brief Медиана расстояния до центра выбранной зоны, м (после уровня 1).
    median_error_m: float
    ## @brief Среднее число умножений на отпечаток.
    multiplications: float
    ## @brief Среднее число умножений прямым способом (матрица моделей).
    direct_multiplications: float
    ## @brief Время на отпечаток, мкс.
    time_us: float
    ## @brief Точность при верном классе по каждому классу.
    per_class: Dict[int, float] = field(default_factory=dict)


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
    ## @brief Всего зон.
    n_zones: int = 0
    ## @brief Наименьшее и наибольшее число комнат в зоне.
    zone_size_range: Tuple[int, int] = (0, 0)
    ## @brief Медиана расстояния от измерения до центра его зоны, м.
    zone_radius_m: float = 0.0
    ## @brief Точность уровня 1 по классу.
    level1_acc: float = 0.0
    ## @brief Точность уровня 1 по зданию.
    level1_building: float = 0.0
    ## @brief Умножений уровня 1 на отпечаток.
    level1_mults: int = 0
    ## @brief Точность уровня 1 по классам.
    level1_per_class: Dict[int, float] = field(default_factory=dict)
    ## @brief Итоги вариантов уровня 2.
    variants: List[VariantResult] = field(default_factory=list)
    ## @brief Наибольшее расхождение выходов БНС и прямых скалярных произведений.
    max_check_error: float = 0.0
    ## @brief Обученная система для проверки отдельных отпечатков.
    system: Optional["FnnSystem"] = None
    ## @brief Строки текстового отчёта.
    log_lines: List[str] = field(default_factory=list)
    ## @brief Время расчёта, с.
    total_time: float = 0.0


class FloorLocalizer:
    """!
    @brief Уровень 2 для одного класса: модели зон и сети БНС.

    @details Признаки — WAP, видимые в обучении на этом этаже, упорядоченные
    по зоне, где их средний уровень наибольший; вход дополняется нулями до
    4^k и нормируется к единичной длине. Для каждого варианта строится своя
    PyramidFnn.
    """

    def __init__(self, z_train: np.ndarray, zone_train: np.ndarray, cfg: FnnConfig,
                 rng: np.random.Generator):
        """!
        @brief Строит модели зон.
        @param z_train RSSI обучения в [0, 1] (S x 520).
        @param zone_train Номер зоны каждого измерения.
        @param cfg Параметры.
        @param rng Генератор случайных чисел.
        """
        zones = np.unique(zone_train)
        mean = np.array([z_train[zone_train == q].mean(0) for q in zones])
        seen = np.flatnonzero(mean.max(0) > 0)
        ## @brief Номера столбцов WAP, подаваемых на вход.
        self.columns = seen[np.lexsort((-mean[:, seen].max(0), mean[:, seen].argmax(0)))]
        ## @brief Основания разрядов входа.
        self.p = FactorBases.for_length(len(self.columns))
        ## @brief Обучающие векторы входа.
        self.x_train = self.prepare(z_train)
        ## @brief Зона каждого обучающего вектора.
        self.zone_train = zone_train
        ## @brief Сеть и номер зоны каждого выхода по вариантам.
        self.nets: Dict[str, Tuple[PyramidFnn, np.ndarray]] = {}

        t = np.array([self.x_train[zone_train == q].mean(0) for q in zones])
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        self.nets[MEAN] = (PyramidFnn.from_templates(t, self.p), zones)

        sets = []
        for q in zones:
            med = MultiplicativeDecomposition.median_factors(
                self.x_train[zone_train == q], self.p, cfg.eps)
            sets.append(MultiplicativeDecomposition.unit_factors(med, self.p)[0])
        self.nets[MEDIAN] = (PyramidFnn(sets, self.p), zones)

        if cfg.templates_per_zone > 1:
            rows, labels = [], []
            for q in zones:
                c = CosineKMeans.fit(self.x_train[zone_train == q], cfg.templates_per_zone, rng)
                rows.append(c)
                labels.extend([q] * len(c))
            self.nets[cfg.multi_name()] = (PyramidFnn.from_templates(np.vstack(rows), self.p),
                                           np.array(labels))

    @property
    def length(self) -> int:
        """!
        @brief Длина входа сети.
        @return prod(p).
        """
        return int(np.prod(self.p))

    def prepare(self, z: np.ndarray) -> np.ndarray:
        """!
        @brief Перевод RSSI в [0, 1] во вход сети.
        @param z Матрица (S x 520).
        @return Матрица (S x N), строки единичной длины.
        """
        out = np.zeros((len(z), self.length))
        out[:, :len(self.columns)] = z[:, self.columns]
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return out / n

    def predict(self, name: str, x: np.ndarray) -> np.ndarray:
        """!
        @brief Зона для подготовленных входов.
        @param name Вариант (из FnnConfig.variant_names()).
        @param x Матрица (S x N) после prepare().
        @return Номера зон.
        """
        if name == NN:
            return self.zone_train[np.argmax(x @ self.x_train.T, axis=1)]
        net, labels = self.nets[name]
        return labels[np.argmax(net.forward(x), axis=1)]

    def check(self, name: str, x: np.ndarray) -> float:
        """!
        @brief Расхождение выходов сети и прямых скалярных произведений с моделями.
        @param name Вариант.
        @param x Матрица (S x N) после prepare().
        @return Наибольшее отклонение; для 1-NN — 0.
        """
        if name == NN or not len(x):
            return 0.0
        net, _ = self.nets[name]
        return float(np.abs(net.forward(x) - x @ net.models().T).max())

    def cost(self, name: str) -> Tuple[int, int]:
        """!
        @brief Умножений на один отпечаток.
        @param name Вариант.
        @return (сетью, прямым умножением); для 1-NN оба равны S·N.
        """
        if name == NN:
            n = self.x_train.size
            return n, n
        net, _ = self.nets[name]
        return net.multiplications(), net.direct_multiplications()


@dataclass
class CheckResult:
    """!
    @brief Итог проверки одного отпечатка.
    """
    ## @brief Номер записи в trainingData.
    row: int
    ## @brief Вариант уровня 2.
    variant: str
    ## @brief Истинный класс.
    true_class: int
    ## @brief Класс по уровню 1.
    pred_class: int
    ## @brief Истинная зона (класс·1000 + номер зоны в классе).
    true_zone: int
    ## @brief Зона по уровню 2 в сети класса уровня 1.
    pred_zone: int
    ## @brief Истинная точка (LONGITUDE, LATITUDE), м.
    true_xy: np.ndarray
    ## @brief Оценка: центр зоны pred_zone, м.
    est_xy: np.ndarray
    ## @brief Расстояние между истинной точкой и оценкой, м.
    error_m: float


class FnnSystem:
    """!
    @brief Обученная двухуровневая система: проверка отдельных отпечатков
    проверочной выборки.

    @details Класс берётся по уровню 1 (SVD), зона — по сети уровня 2
    этого класса, оценка положения — центр выбранной зоны по обучающим
    измерениям.
    """

    def __init__(self, z: np.ndarray, cls: np.ndarray, zone: np.ndarray, xy: np.ndarray,
                 test_idx: np.ndarray, pred_cls: np.ndarray,
                 localizers: Dict[int, FloorLocalizer], centers: Dict[int, np.ndarray],
                 variants: List[str]):
        """!
        @brief Сохраняет обученную систему.
        @param z RSSI в [0, 1] всех измерений.
        @param cls Класс каждого измерения.
        @param zone Зона каждого измерения.
        @param xy Координаты измерений, м.
        @param test_idx Номера записей проверки.
        @param pred_cls Класс уровня 1 для записей test_idx.
        @param localizers Уровень 2 по классам.
        @param centers Центр каждой зоны по обучению.
        @param variants Названия вариантов уровня 2.
        """
        self._z, self._cls, self._zone, self._xy = z, cls, zone, xy
        self._pred = dict(zip(test_idx.tolist(), pred_cls.tolist()))
        self._loc, self._centers = localizers, centers
        ## @brief Названия вариантов уровня 2.
        self.variants = list(variants)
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

    def check(self, row: int, variant: str) -> CheckResult:
        """!
        @brief Локализация одной записи проверки.
        @param row Номер записи в trainingData.
        @param variant Вариант уровня 2.
        @return CheckResult.
        """
        pc = int(self._pred[row])
        loc = self._loc[pc]
        q = int(loc.predict(variant, loc.prepare(self._z[row:row + 1]))[0])
        est = np.asarray(self._centers[q], dtype=float)
        true = self._xy[row].astype(float)
        return CheckResult(row=row, variant=variant, true_class=int(self._cls[row]),
                           pred_class=pc, true_zone=int(self._zone[row]), pred_zone=q,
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
        rep.n_train, rep.n_test = int(train.sum()), int(test.sum())
        rep.n_rooms = len(np.unique(room))
        self.log("Двухуровневая локализация: класс через SVD, зона через БНС")
        self.log(f"Деление: {split_text}")
        self.log(f"  обучение {rep.n_train}, проверка {rep.n_test}, "
                 f"комнат {rep.n_rooms}, из них в проверке {len(np.unique(room[test]))}")

        zone = self._make_zones(cls, room, xy, train, rng)
        centers = {q: xy[train & (zone == q)].mean(0) for q in np.unique(zone[train])}
        own = np.linalg.norm(np.array([centers[q] for q in zone[test]]) - xy[test], axis=1)
        rep.zone_radius_m = float(np.median(own))
        self.log(f"Зоны: по {cfg.rooms_per_zone} комн., всего {rep.n_zones}, "
                 f"комнат в зоне от {rep.zone_size_range[0]} до {rep.zone_size_range[1]}, "
                 f"до центра своей зоны (медиана) {rep.zone_radius_m:.1f} м")

        pred_cls = self._level1(xn, cls, train, test)

        self.log("")
        self.log("Уровень 2: зона внутри класса, БНС (WAP этажа, вход 4^k)")
        classes = np.unique(cls)
        localizers: Dict[int, FloorLocalizer] = {}
        for c in classes:
            m = train & (cls == c)
            localizers[int(c)] = FloorLocalizer(z[m], zone[m], cfg, rng)
            loc = localizers[int(c)]
            self.log(f"  класс {c // 10}/{c % 10}: зон {len(np.unique(zone[m]))}, "
                     f"WAP {len(loc.columns)}, вход {loc.length} = {'·'.join(map(str, loc.p))}")

        test_idx = np.flatnonzero(test)
        self.log("")
        head = (f"{'Модель зоны':24s} {'A_кл, %':>8s} {'A_скв, %':>9s} "
                f"{'d_мед, м':>9s} {'M_БНС':>8s} {'t, мкс':>7s}")
        self.log(head)
        self.log("-" * len(head))
        for name in cfg.variant_names():
            res = self._variant(name, localizers, z, cls, zone, pred_cls, test_idx, xy, centers)
            rep.variants.append(res)
            m_fnn = "—" if name == NN else f"{res.multiplications:.0f}"
            self.log(f"{name:24s} {100 * res.acc_given_class:8.1f} {100 * res.acc_end_to_end:9.1f} "
                     f"{res.median_error_m:9.1f} {m_fnn:>8s} {res.time_us:7.1f}")
        self.log("")
        self.log("Обозначения (по проверочной выборке J):")
        self.log("  A_кл   — доля отпечатков с верной зоной, когда класс")
        self.log("           (здание, этаж) задан истинным;")
        self.log("  A_скв  — доля отпечатков, у которых уровень 1 (SVD) дал верный класс")
        self.log("           и уровень 2 дал верную зону;")
        self.log("  d_мед  — медиана расстояния от точки измерения до центра выбранной зоны")
        self.log("           (класс по уровню 1);")
        self.log("  M_БНС  — среднее число умножений сети уровня 2 на один отпечаток;")
        self.log("           для ближайшего соседа не определено (—);")
        self.log("  t      — время уровня 2 на один отпечаток, мкс.")
        rep.system = FnnSystem(z, cls, zone, xy, test_idx, pred_cls, localizers, centers,
                               cfg.variant_names())
        self.log(f"Проверка: выходы БНС = скалярные произведения с моделями, "
                 f"расхождение не больше {rep.max_check_error:.1e}")
        rep.total_time = perf_counter() - t0
        self.log(f"Время расчёта {rep.total_time:.1f} с")
        return rep

    def _make_zones(self, cls: np.ndarray, room: np.ndarray, xy: np.ndarray,
                    train: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """!
        @brief Номер зоны каждого измерения (класс·1000 + зона).
        @param cls Класс каждого измерения.
        @param room Комната каждого измерения.
        @param xy Координаты измерений.
        @param train Маска обучения.
        @param rng Генератор.
        @return Вектор номеров зон.
        """
        rep = self.report
        zone = np.zeros_like(room)
        sizes = []
        for c in np.unique(cls):
            rooms = np.unique(room[cls == c])
            ctr = np.array([xy[room == r].mean(0) for r in rooms])
            lab = RoomZoning.zones(ctr, self.cfg.rooms_per_zone, rng)
            for r, q in zip(rooms, lab):
                zone[room == r] = c * 1000 + q
            sizes.extend(np.bincount(lab).tolist())
        rep.n_zones = len(sizes)
        rep.zone_size_range = (int(min(sizes)), int(max(sizes)))
        return zone

    def _level1(self, xn: np.ndarray, cls: np.ndarray, train: np.ndarray,
                test: np.ndarray) -> np.ndarray:
        """!
        @brief Уровень 1: класс через SVD-подпространства ранга r.
        @param xn Нормированные отпечатки (N x 520).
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
        self.log(f"Уровень 1: класс через SVD, r = {r}, все {xn.shape[1]} WAP")
        self.log(f"  класс верно {100 * rep.level1_acc:.2f} %, здание "
                 f"{100 * rep.level1_building:.2f} %, умножений {rep.level1_mults}")
        return pred

    def _variant(self, name: str, localizers: Dict[int, FloorLocalizer], z: np.ndarray,
                 cls: np.ndarray, zone: np.ndarray, pred_cls: np.ndarray,
                 test_idx: np.ndarray, xy: np.ndarray,
                 centers: Dict[int, np.ndarray]) -> VariantResult:
        """!
        @brief Один вариант уровня 2 на всей проверке.
        @param name Вариант.
        @param localizers Уровень 2 по классам.
        @param z RSSI в [0, 1].
        @param cls Класс каждого измерения.
        @param zone Зона каждого измерения.
        @param pred_cls Класс уровня 1 для измерений проверки.
        @param test_idx Номера измерений проверки.
        @param xy Координаты измерений.
        @param centers Центр каждой зоны по обучению.
        @return VariantResult.
        """
        true_cls, true_zone = cls[test_idx], zone[test_idx]
        given = np.zeros(len(test_idx), dtype=int)
        e2e = np.zeros(len(test_idx), dtype=int)
        mults = direct = 0.0
        elapsed = 0.0
        per_class = {}
        for c, loc in localizers.items():
            sel = true_cls == c
            if sel.any():
                x = loc.prepare(z[test_idx[sel]])
                t = perf_counter()
                given[sel] = loc.predict(name, x)
                elapsed += perf_counter() - t
                self.report.max_check_error = max(self.report.max_check_error,
                                                  loc.check(name, x))
                per_class[c] = float((given[sel] == true_zone[sel]).mean())
            sel = pred_cls == c
            if sel.any():
                e2e[sel] = loc.predict(name, loc.prepare(z[test_idx[sel]]))
                m, d = loc.cost(name)
                mults += m * sel.sum()
                direct += d * sel.sum()
        n = len(test_idx)
        dist = np.linalg.norm(np.array([centers[q] for q in e2e]) - xy[test_idx], axis=1)
        return VariantResult(name=name,
                             acc_given_class=float((given == true_zone).mean()),
                             acc_end_to_end=float((e2e == true_zone).mean()),
                             median_error_m=float(np.median(dist)),
                             multiplications=mults / n, direct_multiplications=direct / n,
                             time_us=1e6 * elapsed / n, per_class=per_class)
