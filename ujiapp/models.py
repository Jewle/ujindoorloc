# -*- coding: utf-8 -*-
"""!
@file models.py
@brief Модели MVC: состояние просмотрщика точек и состояние исследования.

@details
- ViewerModel — датасет, текущий выбор (здание, этаж, помещение, лимит
  точек), случайная выборка точек и список классов. События:
  "redrawn" — главное окно перерисовано (heatmap следует за ним).
- ResearchModel — параметры исследования, ход выполнения и результат.
  События: "started", "log" (line=…), "finished" (report=…), "failed" (error=…).
"""

import threading
import queue
from typing import Iterator, List, Optional, Tuple

import numpy as np

from . import config
from .data import UjiDataLoader, UjiDataset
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
