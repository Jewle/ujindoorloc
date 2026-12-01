# -*- coding: utf-8 -*-
"""!
@file rooms_controller.py
@brief Контроллер окна «Комнаты».
"""

from ..models import RoomsModel
from ..mvc import Controller
from ..views.rooms_view import RoomsView
from .detail_controller import DetailController


class RoomsController(Controller):
    """!
    @brief Связывает RoomsModel и RoomsView.

    @details Выбор здания обновляет этажи, выбор этажа — таблицу помещений
    и подпись класса. Выбор помещения заполняет таблицу измерений, выбор
    измерения — таблицу его точек доступа. Двойной щелчок по измерению
    открывает окно вектора RSSI этой записи.
    """

    def __init__(self, model: RoomsModel, view: RoomsView):
        """!
        @brief Создаёт контроллер и заполняет окно для текущего класса.
        @param model Модель окна.
        @param view Окно.
        """
        super().__init__(model, view)
        view.bind_commands(self._on_building, self._on_floor, self._on_sort,
                           self._on_sort_column, self._on_room, self._on_measurement,
                           self._open_detail, self._show_waps)
        view.on_close(self.detach)
        view.building = model.building
        view.set_floors(model.ds.floors_of(model.building))
        view.floor = model.floor
        self._show_class()

    @classmethod
    def open(cls, main) -> "RoomsController":
        """!
        @brief Создаёт окно для класса, выбранного в главном окне.
        @param main MainController.
        @return Контроллер.
        """
        model = RoomsModel(main.model)
        view = RoomsView(main.view.window, model.ds.buildings(),
                         list(RoomsModel.SORT_LABELS.values()))
        return cls(model, view)

    # ---------------------------- выбор класса ---------------------------
    def _on_building(self) -> None:
        """!
        @brief Выбрано здание: этажи этого здания, первый этаж.
        """
        floors = self.model.ds.floors_of(self.view.building)
        self.view.set_floors(floors)
        self.view.floor = floors[0]
        self._on_floor()

    def _on_floor(self) -> None:
        """!
        @brief Выбран этаж: пересчитать помещения.
        """
        self.model.select_class(self.view.building, self.view.floor)
        self._show_class()

    def _show_class(self) -> None:
        """!
        @brief Подпись класса, таблица помещений и строка состояния.
        """
        m = self.model
        self.view.set_class(m.class_title())
        n_floor = m.floor_indices().size
        if not m.has_spaces():
            self.view.set_status("В файле нет столбца SPACEID")
        else:
            self.view.set_status(f"Здание {m.building}, этаж {m.floor}: "
                                 f"комнат {m.space_ids.size}, "
                                 f"точек {int(m.space_points.sum())}, "
                                 f"измерений {n_floor}")
        self._show_rooms()

    # ---------------------------- сортировка -----------------------------
    def _on_sort(self) -> None:
        """!
        @brief Выбран режим сортировки в списке.
        """
        label = self.view.sort_label
        mode = next(k for k, v in RoomsModel.SORT_LABELS.items() if v == label)
        self.model.set_sort(mode)
        self._show_rooms()

    def _on_sort_column(self, column: str) -> None:
        """!
        @brief Щелчок по заголовку таблицы помещений.
        @details «SPACEID» — сортировка по номеру; «Измерений» — по числу
        измерений, повторный щелчок меняет направление.
        @param column Ключ столбца: "space" или "count".
        """
        if column == "space":
            mode = "space"
        else:
            mode = "count_asc" if self.model.sort_mode == "count_desc" else "count_desc"
        self.model.set_sort(mode)
        self.view.sort_label = RoomsModel.SORT_LABELS[mode]
        self._show_rooms()

    # ---------------------------- таблицы --------------------------------
    def _show_rooms(self) -> None:
        """!
        @brief Перезаполняет таблицу помещений, сохраняя выбранное.
        """
        m = self.model
        rooms = m.rooms()
        self.view.fill_rooms(f"Комнаты ({len(rooms)})", rooms, m.space)
        if m.space is None:
            self._show_measurements()

    def _on_room(self) -> None:
        """!
        @brief Выбрано помещение: таблица измерений.
        """
        space = self.view.selected_room()
        if space is None or space == self.model.space:
            return
        self.model.select_space(space)
        self._show_measurements()

    def _show_measurements(self) -> None:
        """!
        @brief Перезаполняет таблицу измерений и выделяет первое измерение.
        """
        m = self.model
        rows = m.measurement_rows()
        title = (f"Измерения в комнате {m.space} ({len(rows)})"
                 if m.space is not None else "Измерения")
        self.view.fill_measurements(title, rows)
        if rows:
            self.view.select_first_measurement()
        else:
            self.view.fill_waps("Точки доступа", [])

    def _on_measurement(self) -> None:
        """!
        @brief Выбрано измерение: таблица его точек доступа.
        """
        self._show_waps()

    def _show_waps(self) -> None:
        """!
        @brief Перезаполняет таблицу WAP выбранного измерения.
        """
        row = self.view.selected_measurement()
        if row is None:
            self.view.fill_waps("Точки доступа", [])
            return
        n_wap = len(self.model.ds.wap_cols)
        n_vis = self.model.visible_count(row)
        items = self.model.wap_items(row, self.view.only_visible)
        self.view.fill_waps(f"Запись #{row}: видно {n_vis} из {n_wap}", items)

    def _open_detail(self) -> None:
        """!
        @brief Окно вектора RSSI выбранного измерения.
        """
        row = self.view.selected_measurement()
        if row is not None:
            DetailController.open(self.model.ds, row, self.view.window)
