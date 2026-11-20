# -*- coding: utf-8 -*-
"""!
@file help_view.py
@brief Окно «Справка»: список разделов и текст выбранного раздела.
"""

import tkinter as tk
from tkinter import filedialog, ttk
from tkinter import font as tkfont
from typing import Callable, List, Optional, Sequence, Tuple

from ..help_text import ITEM, MONO, SUBHEAD
from ..mvc import View


class HelpView(View):
    """!
    @brief Виджеты окна справки.

    @details Панель сверху: кнопка «Сохранить в файл…». Слева — список
    разделов, справа — текст раздела только для чтения с прокруткой.
    """

    def __init__(self, master: tk.Misc, titles: Sequence[str]):
        """!
        @brief Строит окно.
        @param master Главное окно.
        @param titles Заголовки разделов по порядку.
        """
        super().__init__(master, "UJIndoorLoc — справка", "1100x760")
        bar = self.make_bar()
        ## @brief Кнопка сохранения справки в текстовый файл.
        self.btn_save = self.add_button(bar, "Сохранить в файл…", None, side=tk.RIGHT)

        paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        left = ttk.Frame(paned)
        ## @brief Список разделов.
        self.toc = ttk.Treeview(left, show="tree", selectmode="browse")
        self.toc.column("#0", width=370)
        for i, title in enumerate(titles):
            self.toc.insert("", tk.END, iid=str(i), text=title)
        self.toc.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        paned.add(left, weight=1)

        right = ttk.Frame(paned)
        base = tkfont.nametofont("TkDefaultFont")
        size = max(12, abs(int(base.actual("size"))))
        ## @brief Текст раздела.
        self.text = tk.Text(right, wrap="word", padx=14, pady=10, state="disabled",
                            font=(base.actual("family"), size))
        ys = ttk.Scrollbar(right, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=ys.set)
        ys.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        paned.add(right, weight=3)

        family = base.actual("family")
        self.text.tag_configure("title", font=(family, size + 4, "bold"), spacing3=10)
        self.text.tag_configure(SUBHEAD, font=(family, size, "bold"),
                                spacing1=10, spacing3=4)
        self.text.tag_configure("para", spacing3=6)
        self.text.tag_configure(ITEM, lmargin1=10, lmargin2=26, spacing3=3)
        mono = tkfont.nametofont("TkFixedFont").actual("family")
        self.text.tag_configure(MONO, font=(mono, size), lmargin1=26,
                                lmargin2=26)

    def bind_commands(self, select: Callable[[int], None], save: Callable[[], None]) -> None:
        """!
        @brief Назначает команды виджетам.
        @param select Выбор раздела: функция с номером раздела.
        @param save «Сохранить в файл…».
        """
        def on_select(_evt):
            sel = self.toc.selection()
            if sel:
                select(int(sel[0]))
        self.toc.bind("<<TreeviewSelect>>", on_select)
        self.btn_save.configure(command=save)

    def select(self, index: int) -> None:
        """!
        @brief Выделяет раздел в списке (вызывает обработчик выбора).
        @param index Номер раздела.
        """
        self.toc.selection_set(str(index))
        self.toc.see(str(index))

    def show(self, title: str, blocks: List[Tuple[str, str]]) -> None:
        """!
        @brief Выводит раздел.
        @param title Заголовок раздела.
        @param blocks Блоки текста: пары (вид блока, текст).
        """
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", tk.END)
        t.insert(tk.END, title + "\n", "title")
        prev = None
        for kind, body in blocks:
            if kind == MONO:
                t.insert(tk.END, body + "\n", MONO)
            elif kind == ITEM:
                t.insert(tk.END, "–  " + body + "\n", ITEM)
            elif kind == SUBHEAD:
                t.insert(tk.END, body + "\n", SUBHEAD)
            else:
                if prev in (MONO, ITEM):
                    t.insert(tk.END, "\n")
                t.insert(tk.END, body + "\n", "para")
            prev = kind
        t.configure(state="disabled")
        t.yview_moveto(0)

    def ask_save_path(self) -> Optional[str]:
        """!
        @brief Диалог сохранения справки.
        @return Путь или None.
        """
        return filedialog.asksaveasfilename(
            parent=self.window, title="Сохранить справку", defaultextension=".txt",
            initialfile="UJIApp_справка.txt",
            filetypes=[("Текст", "*.txt"), ("Все файлы", "*.*")]) or None
