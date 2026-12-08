# -*- coding: utf-8 -*-
"""!
@file fnn_check_view.py
@brief Окно «Проверка отпечатка»: выбор класса, варианта и записи, плоскость XY.
"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, Sequence

from ..mvc import View


class FnnCheckView(View):
    """!
    @brief Виджеты окна «Проверка отпечатка».

    @details
    - верхняя панель: «Класс», «Вариант», «Отпечаток», «Проверить»;
    - в центре — плоскость XY в координатах UJIndoorLoc;
    - под ней — строки итога проверки, внизу — строка состояния.
    """

    def __init__(self, master: tk.Misc):
        """!
        @brief Строит окно.
        @param master Родительское окно.
        """
        super().__init__(master, "UJIndoorLoc — проверка отпечатка", "980x820")
        bar = self.make_bar()
        self.add_label(bar, "Класс:")
        ## @brief Выбранный класс, подпись «здание/этаж».
        self.class_var = tk.StringVar()
        ## @brief Список классов.
        self.class_box = self.add_combobox(bar, self.class_var, 6, padx=(2, 10))
        self.add_label(bar, "Вариант:")
        ## @brief Выбранный вариант уровня 2.
        self.variant_var = tk.StringVar()
        ## @brief Список вариантов.
        self.variant_box = self.add_combobox(bar, self.variant_var, 24, padx=(2, 10))
        self.add_label(bar, "Отпечаток (запись):")
        ## @brief Выбранная запись проверочной выборки.
        self.row_var = tk.StringVar()
        ## @brief Список записей.
        self.row_box = self.add_combobox(bar, self.row_var, 8, padx=(2, 10))
        ## @brief Кнопка «Проверить».
        self.btn_check = self.add_button(bar, "Проверить", None, padx=4)

        ## @brief Текст строки состояния.
        self.status = tk.StringVar(value="")
        self.make_status(self.status)
        ## @brief Итог проверки.
        self.info = tk.StringVar(value="")
        ttk.Label(self.window, textvariable=self.info, font="TkFixedFont", justify=tk.LEFT,
                  padding=(10, 4)).pack(side=tk.BOTTOM, fill=tk.X)
        ## @brief Полотно плоскости XY.
        self.panel = self.make_figure(figsize=(8, 6.5))

    def bind_commands(self, on_class: Callable, check: Callable) -> None:
        """!
        @brief Назначает обработчики.
        @param on_class Выбор класса.
        @param check «Проверить».
        """
        self.class_box.bind("<<ComboboxSelected>>", lambda _e: on_class())
        self.btn_check.configure(command=check)

    def set_classes(self, labels: Sequence[str]) -> None:
        """!
        @brief Список классов.
        @param labels Подписи «здание/этаж».
        """
        self.class_box.configure(values=list(labels))

    def set_variants(self, names: Sequence[str]) -> None:
        """!
        @brief Список вариантов уровня 2.
        @param names Названия.
        """
        self.variant_box.configure(values=list(names))

    def set_rows(self, rows: Sequence[int]) -> None:
        """!
        @brief Список записей; выбирается первая.
        @param rows Номера записей.
        """
        values = [str(r) for r in rows]
        self.row_box.configure(values=values)
        self.row_var.set(values[0] if values else "")

    def set_status(self, text: str) -> None:
        """!
        @brief Текст строки состояния.
        @param text Строка.
        """
        self.status.set(text)

    def set_info(self, text: str) -> None:
        """!
        @brief Текст итога проверки.
        @param text Строки.
        """
        self.info.set(text)
