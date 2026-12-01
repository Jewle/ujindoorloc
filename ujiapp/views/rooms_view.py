# -*- coding: utf-8 -*-
"""!
@file rooms_view.py
@brief Окно «Комнаты»: помещения этажа, измерения в помещении и WAP измерения.
"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, List, Optional, Sequence, Tuple

from ..mvc import View


class RoomsView(View):
    """!
    @brief Виджеты окна «Комнаты».

    @details Панель сверху: Здание, Этаж, Сортировка, справа — номер класса.
    Ниже три таблицы слева направо: помещения этажа (SPACEID, число
    измерений, число точек), измерения выбранного помещения, точки доступа выбранного
    измерения с переключателем «видимые» / «все 520» под ней. Внизу строка состояния.
    """

    ## @brief Столбцы таблицы измерений: (ключ, заголовок, ширина, выравнивание).
    MEAS_COLUMNS = (("row", "Запись", 70, "e"),
                    ("point", "Точка", 55, "center"),
                    ("relpos", "Положение", 80, "center"),
                    ("user", "USERID", 60, "center"),
                    ("phone", "PHONEID", 65, "center"),
                    ("time", "Время (UTC)", 150, "center"),
                    ("seen", "Видно WAP", 80, "e"))

    def __init__(self, master: tk.Misc, buildings: Sequence[int],
                 sort_labels: Sequence[str]):
        """!
        @brief Строит окно.
        @param master Главное окно.
        @param buildings Список зданий.
        @param sort_labels Подписи режимов сортировки помещений.
        """
        super().__init__(master, "UJIndoorLoc — комнаты", "1400x680")
        bar = self.make_bar()

        self.add_label(bar, "Здание:")
        ## @brief Выбранное здание.
        self.bld_var = tk.StringVar()
        ## @brief Список зданий.
        self.bld_box = self.add_combobox(bar, self.bld_var, 5, list(buildings),
                                         padx=(2, 10))
        self.add_label(bar, "Этаж:")
        ## @brief Выбранный этаж.
        self.floor_var = tk.StringVar()
        ## @brief Список этажей.
        self.floor_box = self.add_combobox(bar, self.floor_var, 5, padx=(2, 10))
        self.add_label(bar, "Сортировка комнат:")
        ## @brief Выбранный режим сортировки.
        self.sort_var = tk.StringVar(value=sort_labels[0])
        ## @brief Список режимов сортировки.
        self.sort_box = self.add_combobox(bar, self.sort_var, 32, list(sort_labels),
                                          padx=(2, 10))
        ## @brief Подпись класса.
        self.class_var = tk.StringVar()
        ttk.Label(bar, textvariable=self.class_var,
                  font=("TkDefaultFont", 12, "bold")).pack(side=tk.RIGHT)

        ## @brief Текст строки состояния.
        self.status = tk.StringVar()
        self.make_status(self.status)

        panes = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        panes.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))

        rooms = ttk.Frame(panes)
        ## @brief Заголовок таблицы помещений.
        self.rooms_title = tk.StringVar(value="Комнаты")
        ttk.Label(rooms, textvariable=self.rooms_title).pack(side=tk.TOP, anchor="w")
        ## @brief Таблица помещений.
        self.rooms_tree = self._make_tree(
            rooms, (("space", "SPACEID", 70, "e"), ("count", "Измерений", 80, "e"),
                    ("points", "Точек", 60, "e")))
        panes.add(rooms, weight=1)

        meas = ttk.Frame(panes)
        ## @brief Заголовок таблицы измерений.
        self.meas_title = tk.StringVar(value="Измерения")
        ttk.Label(meas, textvariable=self.meas_title).pack(side=tk.TOP, anchor="w")
        ## @brief Таблица измерений.
        self.meas_tree = self._make_tree(meas, self.MEAS_COLUMNS)
        panes.add(meas, weight=3)

        waps = ttk.Frame(panes)
        ## @brief Заголовок таблицы WAP.
        self.wap_title = tk.StringVar(value="Точки доступа")
        ttk.Label(waps, textvariable=self.wap_title).pack(side=tk.TOP, anchor="w")
        head = ttk.Frame(waps)
        head.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        ## @brief Режим таблицы WAP: "visible" или "all".
        self.wap_mode = tk.StringVar(value="visible")
        ## @brief Переключатель «видимые».
        self.rb_visible = ttk.Radiobutton(head, text="видимые", value="visible",
                                          variable=self.wap_mode)
        self.rb_visible.pack(side=tk.LEFT)
        ## @brief Переключатель «все 520».
        self.rb_all = ttk.Radiobutton(head, text="все 520", value="all",
                                      variable=self.wap_mode)
        self.rb_all.pack(side=tk.LEFT, padx=(10, 0))
        ## @brief Таблица WAP / RSSI.
        self.wap_tree = self._make_tree(
            waps, (("wap", "WAP", 80, "w"), ("rssi", "RSSI, дБм", 75, "e"),
                   ("unit", "[0, 1]", 65, "e"), ("norm", "Нормир.", 65, "e")))
        self.wap_tree.tag_configure("nd", foreground="#999999")
        panes.add(waps, weight=2)

    @staticmethod
    def _make_tree(master: tk.Misc, columns) -> ttk.Treeview:
        """!
        @brief Таблица с вертикальной прокруткой.
        @param master Родительский фрейм.
        @param columns Кортежи (ключ, заголовок, ширина, выравнивание).
        @return Виджет Treeview.
        """
        body = ttk.Frame(master)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(2, 0))
        tree = ttk.Treeview(body, columns=[c[0] for c in columns], show="headings",
                            selectmode="browse")
        for key, title, width, anchor in columns:
            tree.heading(key, text=title)
            tree.column(key, width=width, anchor=anchor, stretch=True)
        vsb = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.LEFT, fill=tk.Y)
        return tree

    # --------------------------- привязка команд --------------------------
    def bind_commands(self, building: Callable, floor: Callable, sort: Callable,
                      sort_by_column: Callable[[str], None], room: Callable,
                      measurement: Callable, open_detail: Callable,
                      wap_mode: Callable) -> None:
        """!
        @brief Назначает обработчики виджетам.
        @param building Выбор здания.
        @param floor Выбор этажа.
        @param sort Выбор режима в списке «Сортировка комнат».
        @param sort_by_column Щелчок по заголовку таблицы помещений (ключ столбца).
        @param room Выбор строки в таблице помещений.
        @param measurement Выбор строки в таблице измерений.
        @param open_detail Двойной щелчок по измерению.
        @param wap_mode Переключение «видимые» / «все 520».
        """
        self.bld_box.bind("<<ComboboxSelected>>", lambda e: building())
        self.floor_box.bind("<<ComboboxSelected>>", lambda e: floor())
        self.sort_box.bind("<<ComboboxSelected>>", lambda e: sort())
        for key in ("space", "count"):
            self.rooms_tree.heading(key, command=lambda k=key: sort_by_column(k))
        self.rooms_tree.bind("<<TreeviewSelect>>", lambda e: room())
        self.meas_tree.bind("<<TreeviewSelect>>", lambda e: measurement())
        self.meas_tree.bind("<Double-1>", lambda e: open_detail())
        self.rb_visible.configure(command=wap_mode)
        self.rb_all.configure(command=wap_mode)

    # --------------------------- значения ---------------------------------
    @property
    def building(self) -> int:
        """!
        @brief Выбранное здание.
        @return BUILDINGID.
        """
        return int(self.bld_var.get())

    @building.setter
    def building(self, value: int) -> None:
        """!
        @brief Установить здание.
        @param value BUILDINGID.
        """
        self.bld_var.set(str(value))

    @property
    def floor(self) -> int:
        """!
        @brief Выбранный этаж.
        @return FLOOR.
        """
        return int(self.floor_var.get())

    @floor.setter
    def floor(self, value: int) -> None:
        """!
        @brief Установить этаж.
        @param value FLOOR.
        """
        self.floor_var.set(str(value))

    @property
    def sort_label(self) -> str:
        """!
        @brief Подпись выбранного режима сортировки.
        @return Строка.
        """
        return self.sort_var.get()

    @sort_label.setter
    def sort_label(self, value: str) -> None:
        """!
        @brief Установить режим сортировки по подписи.
        @param value Подпись режима.
        """
        self.sort_var.set(value)

    @property
    def only_visible(self) -> bool:
        """!
        @brief Показывать только видимые WAP.
        @return True для «видимые», False для «все 520».
        """
        return self.wap_mode.get() == "visible"

    @staticmethod
    def _selected(tree: ttk.Treeview) -> Optional[int]:
        """!
        @brief Первый столбец выбранной строки таблицы.
        @param tree Таблица.
        @return Целое значение или None, если ничего не выбрано.
        """
        sel = tree.selection()
        if not sel:
            return None
        return int(tree.item(sel[0], "values")[0])

    def selected_room(self) -> Optional[int]:
        """!
        @brief Выбранное помещение.
        @return SPACEID или None.
        """
        return self._selected(self.rooms_tree)

    def selected_measurement(self) -> Optional[int]:
        """!
        @brief Выбранное измерение.
        @return Номер записи или None.
        """
        return self._selected(self.meas_tree)

    # --------------------------- заполнение -------------------------------
    def set_floors(self, floors: List[int]) -> None:
        """!
        @brief Заполнить список этажей.
        @param floors Этажи.
        """
        self.floor_box["values"] = floors

    def set_class(self, text: str) -> None:
        """!
        @brief Подпись класса справа на панели.
        @param text Строка.
        """
        self.class_var.set(text)

    def set_status(self, text: str) -> None:
        """!
        @brief Текст строки состояния.
        @param text Строка.
        """
        self.status.set(text)

    @staticmethod
    def _fill(tree: ttk.Treeview, rows: Sequence[Tuple], tags=None) -> None:
        """!
        @brief Перезаполняет таблицу.
        @param tree Таблица.
        @param rows Значения строк.
        @param tags Теги строк (последовательность той же длины) или None.
        """
        tree.delete(*tree.get_children())
        for i, values in enumerate(rows):
            kw = {"tags": (tags[i],)} if tags is not None else {}
            tree.insert("", "end", values=values, **kw)

    def fill_rooms(self, title: str, rooms: Sequence[Tuple[int, int, int]],
                   select: Optional[int] = None) -> None:
        """!
        @brief Заполняет таблицу помещений.
        @param title Заголовок над таблицей.
        @param rooms Тройки (SPACEID, число измерений, число точек).
        @param select SPACEID строки, которую выделить, или None.
        """
        self.rooms_title.set(title)
        self._fill(self.rooms_tree, rooms)
        if select is None:
            return
        for item in self.rooms_tree.get_children():
            if int(self.rooms_tree.item(item, "values")[0]) == select:
                self.rooms_tree.selection_set(item)
                self.rooms_tree.see(item)
                break

    def fill_measurements(self, title: str, rows: Sequence[Tuple]) -> None:
        """!
        @brief Заполняет таблицу измерений.
        @param title Заголовок над таблицей.
        @param rows Строки (см. MEAS_COLUMNS).
        """
        self.meas_title.set(title)
        self._fill(self.meas_tree, rows)

    def select_first_measurement(self) -> None:
        """!
        @brief Выделяет первую строку таблицы измерений, если она есть.
        """
        items = self.meas_tree.get_children()
        if items:
            self.meas_tree.selection_set(items[0])

    def fill_waps(self, title: str, items: Sequence[Tuple]) -> None:
        """!
        @brief Заполняет таблицу точек доступа.
        @param title Заголовок над таблицей.
        @param items Кортежи (имя WAP, сырой RSSI, [0, 1], нормированное,
        виден ли).
        """
        self.wap_title.set(title)
        self._fill(self.wap_tree, [it[:-1] for it in items],
                   ["det" if it[-1] else "nd" for it in items])
