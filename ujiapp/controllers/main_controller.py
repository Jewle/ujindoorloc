# -*- coding: utf-8 -*-
"""!
@file main_controller.py
@brief Контроллер главного окна: каскад списков, карта точек, открытие окон.
"""

from typing import Optional

import numpy as np

from .. import config
from ..models import FnnModel, ResearchModel, ViewerModel
from ..mvc import Controller
from ..points import FloorPointsPlotter, PointsScene
from ..views.main_view import MainView
from .detail_controller import DetailController
from .fnn_controller import FnnController
from .heatmap_controller import HeatmapController
from .help_controller import HelpController
from .prototype_controller import PrototypeController
from .research_controller import ResearchController
from .rooms_controller import RoomsController


class MainController(Controller):
    """!
    @brief Связывает ViewerModel, MainView и библиотеку points.

    @details Смена здания обновляет этажи и помещения, смена
    этажа — помещения, любой выбор перерисовывает карту; клик по точке
    открывает окно вектора RSSI; «Тепловая карта» (меню «Действия») открывает (или поднимает)
    окно тепловой карты, которое следует за выбором класса. Кнопка «Эталон
    класса» открывает график среднего вектора класса, «Комнаты» — окно
    помещений этажа и их измерений, «Исследование…» —
    окно SVD/Фишера/эталонов, «БНС» — окно локализации (класс через SVD,
    комната через ядра БНС), «Справка» — окно справки оператора.
    """

    def __init__(self, model: ViewerModel, view: MainView):
        """!
        @brief Создаёт контроллер, заполняет списки и рисует первый этаж.
        @param model Модель просмотрщика.
        @param view Главное окно.
        """
        super().__init__(model, view)
        ## @brief Рисовальщик точек.
        self.plotter = FloorPointsPlotter(model.ds)
        ## @brief Контроллер окна heatmap (если открыто).
        self.heatmap: Optional[HeatmapController] = None
        ## @brief Контроллер окна эталона (если открыто).
        self.prototype: Optional[PrototypeController] = None
        ## @brief Контроллер окна «Комнаты» (если открыто).
        self.rooms: Optional[RoomsController] = None
        ## @brief Контроллер окна исследования (если открыто).
        self.research: Optional[ResearchController] = None
        ## @brief Модель исследования (живёт дольше окна, хранит отчёт).
        self.research_model: Optional[ResearchModel] = None
        ## @brief Контроллер окна «БНС» (если открыто).
        self.fnn: Optional[FnnController] = None
        ## @brief Модель окна «БНС» (живёт дольше окна, хранит отчёт).
        self.fnn_model: Optional[FnnModel] = None
        ## @brief Контроллер окна справки (если открыто).
        self.help: Optional[HelpController] = None

        view.bind_building(self._on_building_change)
        view.bind_floor(self._on_floor_change)
        view.bind_space(lambda e: self.redraw())
        view.bind_buttons(self.redraw, self.open_heatmap, self.open_prototype,
                          self.open_rooms, self.open_research, self.open_fnn,
                          self.open_help)
        view.panel.connect("pick_event", self._on_pick)

        self._refresh_floor_list()
        self.redraw()

    # ---------------------------- каскад списков -------------------------
    def _on_building_change(self, _evt) -> None:
        """!
        @brief Выбрано здание: обновить этажи (и помещения) и перерисовать.
        @param _evt Событие Tk.
        """
        self._refresh_floor_list()
        self.redraw()

    def _on_floor_change(self, _evt) -> None:
        """!
        @brief Выбран этаж: обновить помещения и перерисовать.
        @param _evt Событие Tk.
        """
        self._refresh_space_list()
        self.redraw()

    def _refresh_floor_list(self) -> None:
        """!
        @brief Этажи текущего здания; выбирается первый, затем обновляются помещения.
        """
        self.view.set_floors(self.model.ds.floors_of(self.view.building))
        self._refresh_space_list()

    def _refresh_space_list(self) -> None:
        """!
        @brief Помещения текущего этажа с пунктом «(все)» в начале.
        """
        if self.model.ds.cols.space is None:
            self.view.set_spaces([config.ALL])
            return
        spaces = self.model.ds.spaces_of(self.view.building, self.view.floor)
        self.view.set_spaces([config.ALL] + [str(s) for s in spaces])

    def sync_selection(self) -> None:
        """!
        @brief Переносит выбор из виджетов в модель.
        """
        self.model.select(self.view.building, self.view.floor, self.view.space)

    # ---------------------------- отрисовка ------------------------------
    def redraw(self) -> None:
        """!
        @brief Перерисовывает карту этажа и строку информации.
        @details Выбор точек — ViewerModel.sample_points(), рисование —
        FloorPointsPlotter. После перерисовки модель рассылает "redrawn",
        и открытая тепловая карта обновляется.
        """
        self.sync_selection()
        m, v = self.model, self.view
        floor_idx = m.floor_subset()
        total = floor_idx.size
        room_idx = m.room_subset()
        shown = m.sample_points(floor_idx, v.points_limit, room_idx)

        title = f"Здание {v.bld_var.get()}, этаж {v.floor_var.get()}"
        if m.room_selected():
            title += f" — SpaceID {v.space_var.get()} выделен ({room_idx.size} точек)"
        self.plotter.draw(v.panel.fig, PointsScene(shown, room_idx, title,
                                                   f"SpaceID {v.space_var.get()}"))
        v.set_info(self._info_text(total, shown.size, room_idx))
        v.panel.draw_idle()
        m.notify_redrawn()

    def _info_text(self, total: int, shown_n: int, room_idx: np.ndarray) -> str:
        """!
        @brief Текст строки информации справа на панели.
        @param total Точек на этаже.
        @param shown_n Показано точек.
        @param room_idx Точки выбранной комнаты.
        @return Строка.
        """
        ds = self.model.ds
        parts = [f"Этаж: {total} точек", f"показано: {shown_n}"]
        if room_idx.size and ds.cols.relpos is not None:
            rp = ds.column_values(room_idx, ds.cols.relpos)
            parts.append(f"в комнате: внутри {int((rp == 1).sum())}, "
                         f"у двери {int((rp == 2).sum())}")
        return " | ".join(parts)

    # ---------------------------- классы ---------------------------------
    def step_class(self, delta: int) -> None:
        """!
        @brief Переход к соседнему классу (здание, этаж) по кругу (◀ ▶ в heatmap).
        @param delta +1 или -1.
        """
        self.sync_selection()
        bld, flr = self.model.neighbour_class(delta)
        self.view.building = bld
        self._refresh_floor_list()
        self.view.floor = flr
        self._refresh_space_list()
        self.redraw()

    # ---------------------------- окна -----------------------------------
    def open_heatmap(self) -> None:
        """!
        @brief Открывает окно тепловой карты или поднимает уже открытое.
        """
        self.sync_selection()
        if self.heatmap is not None and self.heatmap.view.exists():
            self.heatmap.view.lift()
            self.heatmap.refresh()
            return
        self.heatmap = HeatmapController.open(self)

    def open_prototype(self) -> None:
        """!
        @brief Открывает окно эталона класса или поднимает уже открытое.
        """
        self.sync_selection()
        if self.prototype is not None and self.prototype.view.exists():
            self.prototype.view.lift()
            self.prototype.refresh()
            return
        self.prototype = PrototypeController.open(self)

    def open_rooms(self) -> None:
        """!
        @brief Открывает окно «Комнаты» или поднимает уже открытое.
        """
        self.sync_selection()
        if self.rooms is not None and self.rooms.view.exists():
            self.rooms.view.lift()
            return
        self.rooms = RoomsController.open(self)

    def open_research(self) -> None:
        """!
        @brief Открывает окно исследования или поднимает уже открытое.
        """
        if self.research is not None and self.research.view.exists():
            self.research.view.lift()
            return
        if self.research_model is None:
            self.research_model = ResearchModel(self.model.ds)
        self.research = ResearchController.open(self.research_model, self.view.window)

    def open_fnn(self) -> None:
        """!
        @brief Открывает окно «БНС» или поднимает уже открытое.
        """
        if self.fnn is not None and self.fnn.view.exists():
            self.fnn.view.lift()
            return
        if self.fnn_model is None:
            self.fnn_model = FnnModel(self.model.ds)
        self.fnn = FnnController.open(self.fnn_model, self.view.window)

    def open_help(self) -> None:
        """!
        @brief Открывает окно справки или поднимает уже открытое.
        """
        if self.help is not None and self.help.view.exists():
            self.help.view.lift()
            return
        self.help = HelpController.open(self.view.window)

    def _on_pick(self, event) -> None:
        """!
        @brief Клик по точке карты -> окно вектора RSSI.
        @param event matplotlib PickEvent.
        """
        row = FloorPointsPlotter.picked_row(event)
        if row is not None:
            self.show_detail(row)

    def show_detail(self, df_idx: int) -> None:
        """!
        @brief Окно вектора RSSI точки.
        @param df_idx Номер строки датасета.
        """
        DetailController.open(self.model.ds, df_idx, self.view.window)
