# -*- coding: utf-8 -*-
"""!
@file prototype_view.py
@brief Окно «Эталон класса»: средний нормированный вектор класса по 520 WAP.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, Optional

from ..mvc import View
from ..prototype import NORM_LABELS


class PrototypeView(View):
    """!
    @brief Виджеты окна эталона.

    @details Панель: ◀ ▶ (соседний класс), «Нормировка», справа «PNG всех
    классов…». Внизу строка состояния (WAP и значение под курсором), в
    центре полотно matplotlib с панелью навигации.
    """

    def __init__(self, master: tk.Misc):
        """!
        @brief Строит окно.
        @param master Главное окно.
        """
        super().__init__(master, "UJIndoorLoc — эталон класса", "1100x620")
        bar = self.make_bar()
        ## @brief Кнопка «предыдущий класс».
        self.btn_prev = self.add_button(bar, "◀", None, width=3)
        ## @brief Кнопка «следующий класс».
        self.btn_next = self.add_button(bar, "▶", None, width=3, padx=(2, 10))
        self.add_label(bar, "Нормировка:")
        ## @brief Подпись выбранной нормировки.
        self.norm_var = tk.StringVar(value=NORM_LABELS["energy"])
        self.norm_box = self.add_combobox(bar, self.norm_var, 44,
                                          list(NORM_LABELS.values()), padx=(2, 10))
        ## @brief Кнопка экспорта.
        self.btn_export = self.add_button(bar, "PNG всех классов…", None, side=tk.RIGHT)
        ## @brief Текст строки состояния.
        self.status = tk.StringVar()
        self.make_status(self.status)
        ## @brief Полотно графика.
        self.panel = self.make_figure(figsize=(9, 5))

    def bind_commands(self, prev: Callable, next_: Callable, refresh: Callable,
                      export: Callable) -> None:
        """!
        @brief Назначает команды виджетам.
        @param prev ◀.
        @param next_ ▶.
        @param refresh Смена нормировки.
        @param export «PNG всех классов…».
        """
        self.btn_prev.configure(command=prev)
        self.btn_next.configure(command=next_)
        self.norm_box.bind("<<ComboboxSelected>>", lambda e: refresh())
        self.btn_export.configure(command=export)

    def norm_mode(self) -> str:
        """!
        @brief Ключ выбранной нормировки.
        @return "energy" | "unit".
        """
        lbl = self.norm_var.get()
        return next((k for k, v in NORM_LABELS.items() if v == lbl), "energy")

    def set_status(self, text: str) -> None:
        """!
        @brief Текст строки состояния.
        @param text Строка.
        """
        self.status.set(text)

    def ask_directory(self) -> Optional[str]:
        """!
        @brief Диалог выбора папки для PNG.
        @return Путь или None.
        """
        return filedialog.askdirectory(parent=self.window, title="Папка для PNG") or None

    def show_info(self, title: str, text: str) -> None:
        """!
        @brief Информационное окно.
        @param title Заголовок.
        @param text Текст.
        """
        messagebox.showinfo(title, text, parent=self.window)
