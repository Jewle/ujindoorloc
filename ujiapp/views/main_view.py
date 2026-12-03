# -*- coding: utf-8 -*-
"""!
@file main_view.py
@brief Главное окно: выбор здания/этажа/помещения и карта точек.
"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, List, Optional, Sequence

from .. import config
from ..mvc import View


class MainView(View):
    """!
    @brief Виджеты главного окна «UJIndoorLoc — просмотр точек по помещениям».

    @details Панель сверху: Здание, Этаж, Помещение, Точек, «Обновить»,
    выпадающее меню «Действия» («Тепловая карта», «Эталон класса»,
    «Комнаты», «Исследование…»), «БНС» и «Справка», справа — строка информации. Под ней — полотно
    matplotlib с панелью навигации. Команды назначает контроллер через bind_*().
    """

    ## @brief Пункты меню «Действия» по порядку.
    ACTIONS = ("Тепловая карта", "Эталон класса", "Комнаты", "Исследование…")

    def __init__(self, buildings: Sequence[int]):
        """!
        @brief Строит окно.
        @param buildings Список зданий для первого выпадающего списка.
        """
        super().__init__(None, "UJIndoorLoc — просмотр точек по помещениям", "1100x820")
        bar = self.make_bar()

        self.add_label(bar, "Здание:")
        ## @brief Выбранное здание.
        self.bld_var = tk.StringVar()
        ## @brief Список зданий.
        self.bld_box = self.add_combobox(bar, self.bld_var, 5, list(buildings),
                                         padx=(2, 10))
        self.bld_box.current(0)

        self.add_label(bar, "Этаж:")
        ## @brief Выбранный этаж.
        self.floor_var = tk.StringVar()
        ## @brief Список этажей.
        self.floor_box = self.add_combobox(bar, self.floor_var, 5, padx=(2, 10))

        self.add_label(bar, "Помещение:")
        ## @brief Выбранное помещение.
        self.space_var = tk.StringVar()
        ## @brief Список помещений.
        self.space_box = self.add_combobox(bar, self.space_var, 8, padx=(2, 10))

        self.add_label(bar, "Точек:")
        ## @brief Лимит точек.
        self.npts_var = tk.IntVar(value=config.POINTS_PER_VIEW)
        self.add_spinbox(bar, self.npts_var, 1, 100000, 50, 8, padx=(2, 10))

        ## @brief Кнопка «Обновить».
        self.btn_refresh = self.add_button(bar, "Обновить", None, padx=4)
        ## @brief Кнопка выпадающего меню «Действия».
        self.btn_actions = ttk.Menubutton(bar, text="Действия")
        self.btn_actions.pack(side=tk.LEFT, padx=4)
        ## @brief Меню «Действия»: тепловая карта, эталон класса, комнаты, исследование.
        self.actions_menu = tk.Menu(self.btn_actions, tearoff=False)
        for label in self.ACTIONS:
            self.actions_menu.add_command(label=label)
        self.btn_actions["menu"] = self.actions_menu
        ## @brief Кнопка окна «БНС».
        self.btn_fnn = self.add_button(bar, "БНС", None, padx=4)
        ## @brief Кнопка «Справка».
        self.btn_help = self.add_button(bar, "Справка", None, padx=4)

        ## @brief Текст строки информации справа.
        self.info_var = tk.StringVar()
        self.add_label(bar, textvariable=self.info_var, side=tk.RIGHT)

        ## @brief Полотно карты точек.
        self.panel = self.make_figure(figsize=(8, 6))

    # --------------------------- привязка команд --------------------------
    def bind_building(self, cb: Callable) -> None:
        """!
        @brief Обработчик выбора здания.
        @param cb Функция с аргументом-событием.
        """
        self.bld_box.bind("<<ComboboxSelected>>", cb)

    def bind_floor(self, cb: Callable) -> None:
        """!
        @brief Обработчик выбора этажа.
        @param cb Функция с аргументом-событием.
        """
        self.floor_box.bind("<<ComboboxSelected>>", cb)

    def bind_space(self, cb: Callable) -> None:
        """!
        @brief Обработчик выбора помещения.
        @param cb Функция с аргументом-событием.
        """
        self.space_box.bind("<<ComboboxSelected>>", cb)

    def bind_buttons(self, refresh: Callable, heatmap: Callable, prototype: Callable,
                     rooms: Callable, research: Callable, fnn: Callable,
                     help_: Callable) -> None:
        """!
        @brief Команды кнопок «Обновить», «БНС», «Справка» и пунктов меню «Действия».
        @param refresh «Обновить».
        @param heatmap «Тепловая карта».
        @param prototype «Эталон класса».
        @param rooms «Комнаты».
        @param research «Исследование…».
        @param fnn «БНС».
        @param help_ «Справка».
        """
        self.btn_refresh.configure(command=refresh)
        self.btn_fnn.configure(command=fnn)
        self.btn_help.configure(command=help_)
        for i, cmd in enumerate((heatmap, prototype, rooms, research)):
            self.actions_menu.entryconfigure(i, command=cmd)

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
    def space(self) -> Optional[int]:
        """!
        @brief Выбранное помещение.
        @return SPACEID или None для «(все)».
        """
        v = self.space_var.get()
        return None if v in ("", config.ALL) else int(v)

    @property
    def points_limit(self) -> int:
        """!
        @brief Значение спинбокса «Точек».
        @return Целое число.
        """
        return int(self.npts_var.get())

    def set_floors(self, floors: List[int]) -> None:
        """!
        @brief Заполнить список этажей и выбрать первый.
        @param floors Этажи.
        """
        self.floor_box["values"] = floors
        if floors:
            self.floor_box.current(0)

    def set_spaces(self, spaces: List[str]) -> None:
        """!
        @brief Заполнить список помещений и выбрать первый пункт.
        @param spaces Подписи пунктов (первый — «(все)»).
        """
        self.space_box["values"] = spaces
        self.space_box.current(0)

    def set_info(self, text: str) -> None:
        """!
        @brief Текст строки информации.
        @param text Строка.
        """
        self.info_var.set(text)
