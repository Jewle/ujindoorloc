# -*- coding: utf-8 -*-
"""!
@file detail_view.py
@brief Окно «Запись № k — RSSI по 520 WAP»: метаданные точки и таблица RSSI.
"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, List, Sequence, Tuple

from ..mvc import View


class DetailView(View):
    """!
    @brief Виджеты окна вектора RSSI одной точки.

    @details Сверху — метаданные в две колонки (жирное имя, значение), ниже —
    «Обнаружено WAP: n из 520» и флажок «только обнаруженные», затем таблица
    WAP / RSSI с прокруткой. Необнаруженные WAP выводятся серым «—».
    """

    def __init__(self, master: tk.Misc, row_id: int, n_waps: int,
                 meta: Sequence[Tuple[str, object]], n_detected: int):
        """!
        @brief Строит окно.
        @param master Родительское окно.
        @param row_id Номер записи (для заголовка).
        @param n_waps Всего WAP (520).
        @param meta Пары (имя поля, значение) для шапки.
        @param n_detected Число обнаруженных WAP в точке.
        """
        super().__init__(master, f"Запись #{row_id} — RSSI по {n_waps} WAP", "440x640")
        win = self.window

        head = ttk.Frame(win, padding=8)
        head.pack(side=tk.TOP, fill=tk.X)
        for i, (k, v) in enumerate(meta):
            ttk.Label(head, text=f"{k}:", font=("TkDefaultFont", 9, "bold")
                      ).grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=4, pady=1)
            ttk.Label(head, text=str(v)).grid(row=i // 2, column=(i % 2) * 2 + 1,
                                              sticky="w", padx=4, pady=1)

        ctl = ttk.Frame(win, padding=(8, 2))
        ctl.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(ctl, text=f"Обнаружено WAP: {n_detected} из {n_waps}").pack(side=tk.LEFT)
        ## @brief Флажок «только обнаруженные».
        self.only_det = tk.BooleanVar(value=True)

        body = ttk.Frame(win)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=8)
        ## @brief Таблица WAP / RSSI.
        self.tree = ttk.Treeview(body, columns=("wap", "rssi"), show="headings")
        self.tree.heading("wap", text="WAP")
        self.tree.heading("rssi", text="RSSI, дБм")
        self.tree.column("wap", width=160, anchor="w")
        self.tree.column("rssi", width=140, anchor="center")
        vsb = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.LEFT, fill=tk.Y)
        self.tree.tag_configure("nd", foreground="#999999")

        self._ctl = ctl

    def bind_toggle(self, cb: Callable[[], None]) -> None:
        """!
        @brief Создаёт флажок «только обнаруженные» с обработчиком.
        @param cb Функция перезаполнения таблицы.
        """
        ttk.Checkbutton(self._ctl, text="только обнаруженные", variable=self.only_det,
                        command=cb).pack(side=tk.RIGHT)

    def fill(self, items: List[Tuple[str, object, bool]]) -> None:
        """!
        @brief Перезаполняет таблицу.
        @param items Тройки (имя WAP, показываемое значение, обнаружен ли).
        """
        self.tree.delete(*self.tree.get_children())
        for name, shown, detected in items:
            self.tree.insert("", "end", values=(name, shown),
                             tags=("det" if detected else "nd",))
