# -*- coding: utf-8 -*-
"""!
@file models.py
@brief Модели MVC: состояние просмотрщика точек и состояние исследования.

@details
- ViewerModel — датасет, текущий выбор (здание, этаж, помещение, лимит
  точек), случайная выборка точек и список классов. События:
  "redrawn" — главное окно перерисовано (heatmap следует за ним).
- RoomsModel — окно «Комнаты»: помещения этажа с числом измерений,
  измерения выбранного помещения и вектор RSSI выбранного измерения.
- ResearchModel — параметры исследования, ход выполнения и результат.
  События: "started", "log" (line=…), "finished" (report=…), "failed" (error=…).
- FnnModel — окно «БНС»: параметры двухуровневой локализации, расчёт в
  отдельном потоке и результат. События те же, что у ResearchModel.
"""

import threading
import queue
from datetime import datetime, timezone
from typing import Iterator, List, Optional, Tuple

import numpy as np

from . import config
from .data import RssiNormalizer, UjiDataLoader, UjiDataset
from .fnn_research import FnnConfig, FnnReport, FnnStudy
from .math_core import RoomStatistics, RssiMath
from .mvc import Model
from .research import ExperimentConfig, ExperimentReport, ExperimentRunner


class ViewerModel(Model):
    """!
    @brief Состояние главного окна и выборки точек.
    """

    def __init__(self, dataset: UjiDataset, points_per_view: int = config.POINTS_PER_VIEW,
                 sample_mode: str = config.SAMPLE_MODE, seed: int = config.RANDOM_SEED):
        """!
        @brief Создаёт модель.
        @param dataset Обучающая выборка.
        @param points_per_view Лимит точек на карте по умолчанию.
        @param sample_mode "random" или "first".
        @param seed Зерно генератора выборки точек.
        """
        super().__init__()
        ## @brief Датасет.
        self.ds = dataset
        ## @brief Генератор случайной выборки точек.
        self.rng = np.random.default_rng(seed)
        ## @brief Режим выборки.
        self.sample_mode = sample_mode
        ## @brief Лимит точек по умолчанию.
        self.points_per_view = points_per_view
        ## @brief Текущее здание.
        self.building: int = 0
        ## @brief Текущий этаж.
        self.floor: int = 0
        ## @brief Текущее помещение (None — все).
        self.space: Optional[int] = None

    # ---------------------------- выбор -----------------------------------
    def select(self, building: int, floor: int, space: Optional[int]) -> None:
        """!
        @brief Запоминает текущий выбор.
        @param building BUILDINGID.
        @param floor FLOOR.
        @param space SPACEID или None.
        """
        self.building, self.floor = int(building), int(floor)
        self.space = None if space is None else int(space)

    def room_selected(self) -> bool:
        """!
        @brief Выбрано ли конкретное помещение.
        @return True, если есть столбец SPACEID и выбран не «(все)».
        """
        return self.ds.cols.space is not None and self.space is not None

    def floor_subset(self) -> np.ndarray:
        """!
        @brief Все точки текущего этажа.
        @return Номера строк.
        """
        return self.ds.floor_indices(self.building, self.floor)

    def room_subset(self) -> np.ndarray:
        """!
        @brief Точки выбранного помещения (пусто, если не выбрано).
        @return Номера строк.
        """
        if not self.room_selected():
            return np.array([], dtype=int)
        return self.ds.room_indices(self.building, self.floor, self.space)

    def sample_points(self, floor_idx: np.ndarray, n: int,
                      room_idx: np.ndarray) -> np.ndarray:
        """!
        @brief Какие точки этажа показать.
        @details Если точек больше n, берутся n случайных (или первых),
        затем к ним принудительно добавляются точки выбранной комнаты.
        @param floor_idx Все точки этажа.
        @param n Лимит.
        @param room_idx Точки комнаты.
        @return Номера строк для показа.
        """
        n = max(1, int(n))
        shown = floor_idx
        if floor_idx.size > n:
            shown = (self.rng.choice(floor_idx, size=n, replace=False)
                     if self.sample_mode == "random" else floor_idx[:n])
        if room_idx.size:
            shown = np.union1d(shown, room_idx)   # гарантируем точки комнаты в кадре
        return shown

    # ---------------------------- классы ----------------------------------
    def classes(self) -> List[Tuple[int, int]]:
        """!
        @brief Все классы (здание, этаж).
        @return Отсортированный список пар.
        """
        return self.ds.classes()

    def class_title(self, bld: int, flr: int) -> str:
        """!
        @brief Подпись класса «Класс k/13: здание b, этаж f».
        @param bld BUILDINGID.
        @param flr FLOOR.
        @return Строка.
        """
        cls = self.classes()
        k = cls.index((bld, flr)) + 1 if (bld, flr) in cls else 0
        return f"Класс {k}/{len(cls)}: здание {bld}, этаж {flr}"

    def class_subset(self) -> Tuple[np.ndarray, str]:
        """!
        @brief Точки и подпись текущего класса.
        @return (номера строк, подпись).
        """
        return self.floor_subset(), self.class_title(self.building, self.floor)

    def all_classes(self) -> Iterator[Tuple[np.ndarray, str, str]]:
        """!
        @brief Все классы для экспорта PNG.
        @return Итератор (номера строк, подпись, имя файла).
        """
        for bld, flr in self.classes():
            yield (self.ds.floor_indices(bld, flr), self.class_title(bld, flr),
                   f"heatmap_b{bld}_f{flr}.png")

    def neighbour_class(self, delta: int) -> Tuple[int, int]:
        """!
        @brief Соседний класс по кругу.
        @param delta +1 — следующий, -1 — предыдущий.
        @return (здание, этаж).
        """
        cls = self.classes()
        cur = (self.building, self.floor)
        k = (cls.index(cur) + delta) % len(cls) if cur in cls else 0
        return cls[k]

    def notify_redrawn(self) -> None:
        """!
        @brief Сообщает подписчикам, что главное окно перерисовано.
        """
        self.emit("redrawn")


class RoomsModel(Model):
    """!
    @brief Состояние окна «Комнаты».

    @details Выбор: здание, этаж (= класс), помещение и одно измерение в
    нём. Помещения этажа хранятся вместе с числом измерений и числом разных
    точек (пар координат) и выводятся в выбранном порядке сортировки.
    """

    ## @brief Подписи режимов сортировки помещений.
    SORT_LABELS = {"space": "по номеру",
                   "count_desc": "по числу измерений, больше сначала",
                   "count_asc": "по числу измерений, меньше сначала"}

    def __init__(self, viewer: ViewerModel):
        """!
        @brief Создаёт модель для класса, выбранного в главном окне.
        @param viewer Модель главного окна (датасет и список классов).
        """
        super().__init__()
        ## @brief Модель главного окна.
        self.viewer = viewer
        ## @brief Датасет.
        self.ds = viewer.ds
        ## @brief Текущее здание.
        self.building: int = viewer.building
        ## @brief Текущий этаж.
        self.floor: int = viewer.floor
        ## @brief Режим сортировки помещений.
        self.sort_mode: str = "space"
        ## @brief Номера помещений этажа (по возрастанию).
        self.space_ids = np.array([], dtype=np.int64)
        ## @brief Число измерений в каждом помещении.
        self.space_counts = np.array([], dtype=np.int64)
        ## @brief Число разных точек (пар координат) в каждом помещении.
        self.space_points = np.array([], dtype=np.int64)
        ## @brief Выбранное помещение.
        self.space: Optional[int] = None
        ## @brief Перевод RSSI в [0, 1] и нормирование вектора.
        self.normalizer = RssiNormalizer()
        self.select_class(self.building, self.floor)

    # ---------------------------- выбор -----------------------------------
    def has_spaces(self) -> bool:
        """!
        @brief Есть ли в файле столбец SPACEID.
        @return True, если есть.
        """
        return self.ds.cols.space is not None

    def select_class(self, building: int, floor: int) -> None:
        """!
        @brief Выбирает здание и этаж и пересчитывает помещения.
        @param building BUILDINGID.
        @param floor FLOOR.
        """
        self.building, self.floor = int(building), int(floor)
        self.space = None
        if not self.has_spaces():
            self.space_ids = np.array([], dtype=np.int64)
            self.space_counts = np.array([], dtype=np.int64)
            self.space_points = np.array([], dtype=np.int64)
            return
        idx = self.floor_indices()
        spaces = self.ds.column_values(idx, self.ds.cols.space)
        self.space_ids, self.space_counts = RoomStatistics.counts(spaces)
        x, y = self.ds.coords(idx)
        self.space_points = RoomStatistics.point_counts(spaces, x, y, self.space_ids)

    def select_space(self, space: Optional[int]) -> None:
        """!
        @brief Выбирает помещение.
        @param space SPACEID или None.
        """
        self.space = None if space is None else int(space)

    def set_sort(self, mode: str) -> None:
        """!
        @brief Режим сортировки помещений.
        @param mode Ключ из SORT_LABELS.
        """
        if mode in self.SORT_LABELS:
            self.sort_mode = mode

    # ---------------------------- данные ----------------------------------
    def floor_indices(self) -> np.ndarray:
        """!
        @brief Все измерения текущего этажа.
        @return Номера строк.
        """
        return self.ds.floor_indices(self.building, self.floor)

    def class_title(self) -> str:
        """!
        @brief Подпись текущего класса «Класс k/13: здание b, этаж f».
        @return Строка.
        """
        return self.viewer.class_title(self.building, self.floor)

    def rooms(self) -> List[Tuple[int, int, int]]:
        """!
        @brief Помещения этажа в порядке сортировки.
        @return Список троек (SPACEID, число измерений, число точек).
        """
        order = RoomStatistics.order(self.space_ids, self.space_counts, self.sort_mode)
        return [(int(self.space_ids[i]), int(self.space_counts[i]),
                 int(self.space_points[i])) for i in order]

    def room_indices(self) -> np.ndarray:
        """!
        @brief Измерения выбранного помещения.
        @return Номера строк; пусто, если помещение не выбрано.
        """
        if self.space is None or not self.has_spaces():
            return np.array([], dtype=int)
        return self.ds.room_indices(self.building, self.floor, self.space)

    def measurement_rows(self) -> List[Tuple]:
        """!
        @brief Строки таблицы измерений выбранного помещения.
        @return Список кортежей (номер записи, номер точки в помещении,
        положение, USERID, PHONEID, время, число видимых WAP). Отсутствующие
        поля — «—».
        """
        idx = self.room_indices()
        if not idx.size:
            return []
        seen = RssiMath.detected_counts(self.ds.rssi(idx), config.NOT_DETECTED)
        point = RoomStatistics.point_numbers(*self.ds.coords(idx))
        cols = {n: self.ds.meta_column(n) for n in
                ("RELATIVEPOSITION", "USERID", "PHONEID", "TIMESTAMP")}
        vals = {n: (self.ds.column_values(idx, c) if c is not None else None)
                for n, c in cols.items()}
        out = []
        for k, row in enumerate(idx):
            relpos = ("—" if vals["RELATIVEPOSITION"] is None else
                      config.RELPOS_SHORT.get(int(vals["RELATIVEPOSITION"][k]),
                                              str(vals["RELATIVEPOSITION"][k])))
            user = "—" if vals["USERID"] is None else int(vals["USERID"][k])
            phone = "—" if vals["PHONEID"] is None else int(vals["PHONEID"][k])
            stamp = ("—" if vals["TIMESTAMP"] is None
                     else self.format_time(vals["TIMESTAMP"][k]))
            out.append((int(row), int(point[k]), relpos, user, phone, stamp,
                        int(seen[k])))
        return out

    @staticmethod
    def format_time(value) -> str:
        """!
        @brief Время измерения из UNIX-времени.
        @param value Секунды от 1970-01-01 UTC.
        @return «ГГГГ-ММ-ДД чч:мм:сс» (UTC) или исходное значение строкой.
        """
        try:
            return datetime.fromtimestamp(int(value), timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S")
        except (ValueError, OverflowError, OSError):
            return str(value)

    def wap_items(self, row: int, only_visible: bool) -> List[Tuple]:
        """!
        @brief Точки доступа одного измерения для таблицы WAP.
        @details Три вида значения: сырой RSSI из файла (дБм, 100 — не
        видна); перевод в [0, 1] (100 -> -105 дБм -> 0, 0 дБм -> 1);
        нормированный вектор — [0, 1], делённый на длину всего вектора
        из 520 значений (как в исследовании).
        @param row Номер записи.
        @param only_visible True — только видимые (RSSI ≠ 100), False — все 520.
        @return Кортежи (имя WAP, сырой RSSI, [0, 1], нормированное, видна ли).
        """
        raw = self.ds.rssi(np.array([row]))
        unit = self.normalizer.unit(raw)[0]
        norm = self.normalizer.full(raw)[0]
        vals = raw[0].astype(np.int64)
        order = RssiMath.detected_order(vals, config.NOT_DETECTED,
                                        include_missing=not only_visible)
        items = []
        for j in order:
            v = int(vals[j])
            items.append((self.ds.wap_cols[j], v, f"{unit[j]:.4f}", f"{norm[j]:.4f}",
                          v != config.NOT_DETECTED))
        return items

    def visible_count(self, row: int) -> int:
        """!
        @brief Число видимых WAP в измерении.
        @param row Номер записи.
        @return Число WAP с RSSI ≠ 100.
        """
        vals = self.ds.rssi(np.array([row]))
        return int(RssiMath.detected_counts(vals, config.NOT_DETECTED)[0])


class ResearchModel(Model):
    """!
    @brief Состояние окна исследования: параметры, выполнение, отчёт.

    @details Эксперимент выполняется в отдельном потоке, чтобы окно не
    зависало. Строки отчёта и итог складываются в потокобезопасную очередь;
    контроллер периодически вызывает poll() из главного потока Tk, и уже
    poll() рассылает события. Так подписчики (виджеты Tk) всегда вызываются
    из главного потока.
    """

    def __init__(self, train: UjiDataset, val_path: str = config.VAL_CSV_PATH,
                 loader: Optional[UjiDataLoader] = None):
        """!
        @brief Создаёт модель.
        @param train Обучающая выборка (уже загружена главным окном).
        @param val_path Путь к валидационной выборке.
        @param loader Загрузчик CSV.
        """
        super().__init__()
        ## @brief Обучающая выборка.
        self.train = train
        ## @brief Путь к валидации.
        self.val_path = val_path
        ## @brief Загрузчик.
        self.loader = loader or UjiDataLoader()
        ## @brief Параметры.
        self.cfg = ExperimentConfig()
        ## @brief Последний отчёт.
        self.report: Optional[ExperimentReport] = None
        self._val: Optional[UjiDataset] = None
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        """!
        @brief Идёт ли эксперимент.
        @return True, пока рабочий поток жив.
        """
        return self._thread is not None and self._thread.is_alive()

    def pending(self) -> bool:
        """!
        @brief Есть ли в очереди неразобранные события.
        @return True, если poll() ещё есть что разослать.
        """
        return not self._queue.empty()

    def set_val_path(self, path: str) -> None:
        """!
        @brief Новый путь к валидации (сбрасывает загруженную).
        @param path Путь к CSV.
        """
        self.val_path = path
        self._val = None

    def start(self) -> None:
        """!
        @brief Запускает эксперимент в рабочем потоке.
        """
        if self.running:
            return
        self.emit("started")
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        """!
        @brief Тело рабочего потока: загрузка валидации и ExperimentRunner.run().
        """
        q = self._queue
        try:
            if self._val is None:
                q.put(("log", f"Загрузка валидации: {self.val_path}"))
                self._val = self.loader.load(self.val_path)
                q.put(("log", f"  {self._val.path}\n"))
            runner = ExperimentRunner(self.train, self._val, self.cfg,
                                      log=lambda line: q.put(("log", line)))
            q.put(("finished", runner.run()))
        except Exception as exc:                       # показать ошибку в окне
            q.put(("failed", exc))

    def poll(self) -> None:
        """!
        @brief Разбирает очередь и рассылает события (вызывать из потока Tk).
        """
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                return
            if kind == "log":
                self.emit("log", line=payload)
            elif kind == "finished":
                self.report = payload
                self.emit("finished", report=payload)
            else:
                self.emit("failed", error=payload)


class FnnModel(Model):
    """!
    @brief Состояние окна «БНС»: параметры, выполнение, отчёт.

    @details Эксперимент выполняется в отдельном потоке. Строки отчёта и
    итог складываются в очередь; poll() вызывается из главного потока Tk и
    рассылает события "log", "finished", "failed".
    """

    def __init__(self, train: UjiDataset):
        """!
        @brief Создаёт модель.
        @param train trainingData (уже загружена главным окном).
        """
        super().__init__()
        ## @brief Данные.
        self.train = train
        ## @brief Параметры.
        self.cfg = FnnConfig()
        ## @brief Последний отчёт.
        self.report: Optional[FnnReport] = None
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        """!
        @brief Идёт ли расчёт.
        @return True, пока рабочий поток жив.
        """
        return self._thread is not None and self._thread.is_alive()

    def pending(self) -> bool:
        """!
        @brief Есть ли в очереди неразобранные события.
        @return True, если poll() ещё есть что разослать.
        """
        return not self._queue.empty()

    def start(self) -> None:
        """!
        @brief Запускает расчёт в рабочем потоке.
        """
        if self.running:
            return
        self.emit("started")
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        """!
        @brief Тело рабочего потока: FnnStudy.run().
        """
        q = self._queue
        try:
            study = FnnStudy(self.train, self.cfg, log=lambda line: q.put(("log", line)))
            q.put(("finished", study.run()))
        except Exception as exc:                       # показать ошибку в окне
            q.put(("failed", exc))

    def poll(self) -> None:
        """!
        @brief Разбирает очередь и рассылает события (вызывать из потока Tk).
        """
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                return
            if kind == "log":
                self.emit("log", line=payload)
            elif kind == "finished":
                self.report = payload
                self.emit("finished", report=payload)
            else:
                self.emit("failed", error=payload)
