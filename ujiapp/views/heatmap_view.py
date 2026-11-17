# -*- coding: utf-8 -*-
"""!
@file heatmap_view.py
@brief Окно «Тепловая карта»: тепловая карта RSSI текущего класса.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, Optional

from .. import config
from ..mvc import View


class HeatmapView(View):
    """!
    @brief Виджеты окна тепловой карты.

    @details Панель: ◀ ▶ (соседний класс), флажок «только WAP, видимые в
    классе», «Сортировка WAP», справа «PNG всех классов…». Внизу строка
    состояния, в центре полотно matplotlib с панелью навигации.
    """

    def __init__(self, master: tk.Misc):
        """!
        @brief Строит окно.
        @param master Главное окно.
        """
        super().__init__(master, "UJIndoorLoc — тепловая карта RSSI класса", "1100x760")
        bar = self.make_bar()
        ## @brief Кнопка «предыдущий класс».
        self.btn_prev = self.add_button(bar, "◀", None, width=3)
        ## @brief Кнопка «следующий класс».
        self.btn_next = self.add_button(bar, "▶", None, width=3, padx=(2, 10))

        ## @brief Флажок «только видимые WAP».
        self.only_seen = tk.BooleanVar(value=config.HEAT_ONLY_SEEN)
        self.chk_seen = self.add_checkbutton(bar, "только WAP, видимые в классе",
                                             self.only_seen, None, padx=(0, 10))

        self.add_label(bar, "Сортировка WAP:")
        ## @brief Подпись выбранной сортировки.
        self.sort_var = tk.StringVar(value=config.WAP_SORT_LABELS[config.HEAT_WAP_SORT])
        self.sort_box = self.add_combobox(bar, self.sort_var, 22,
                                          list(config.WAP_SORT_LABELS.values()),
                                          padx=(2, 10))

        ## @brief Кнопка экспорта.
        self.btn_export = self.add_button(bar, "PNG всех классов…", None, side=tk.RIGHT)

        ## @brief Текст строки состояния.
        self.status = tk.StringVar()
        self.make_status(self.status)

        ## @brief Полотно тепловой карты.
        self.panel = self.make_figure(figsize=(9, 6))

    def bind_commands(self, prev: Callable, next_: Callable, refresh: Callable,
                      export: Callable) -> None:
        """!
        @brief Назначает команды виджетам.
        @param prev ◀.
        @param next_ ▶.
        @param refresh Флажок и выбор сортировки (перерисовка).
        @param export «PNG всех классов…».
        """
        self.btn_prev.configure(command=prev)
        self.btn_next.configure(command=next_)
        self.chk_seen.configure(command=refresh)
        self.sort_box.bind("<<ComboboxSelected>>", lambda e: refresh())
        self.btn_export.configure(command=export)

    def sort_mode(self) -> str:
        """!
        @brief Режим сортировки по подписи в списке.
        @return "mean" | "freq" | "index".
        """
        lbl = self.sort_var.get()
        return next((k for k, v in config.WAP_SORT_LABELS.items() if v == lbl),
                    config.HEAT_WAP_SORT)

    def set_status(self, text: str) -> None:
        """!
        @brief Текст строки состояния.
        @param text Строка.
        """
        self.status.set(text)

    def ask_directory(self) -> Optional[str]:
        """!
        @brief Диалог выбора папки для PNG.
        @return Путь или None при отмене.
        """
        out = filedialog.askdirectory(parent=self.window, title="Папка для PNG")
        return out or None

    def show_info(self, title: str, text: str) -> None:
        """!
        @brief Информационное окно.
        @param title Заголовок.
        @param text Текст.
        """
        messagebox.showinfo(title, text, parent=self.window)
