# -*- coding: utf-8 -*-
"""!
@file fnn_view.py
@brief Окно «БНС»: параметры двухуровневой локализации, консоль и графики.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, Optional, Sequence

from ..mvc import FigurePanel, View


class FnnView(View):
    """!
    @brief Виджеты окна «БНС».

    @details
    - верхняя панель: «Деление», «Ранг SVD», «Степень d», «Ядра», «Запустить»,
      «Проверка отпечатка…», справа — «Сохранить отчёт» и «Сохранить графики»;
    - слева — консоль (текстовый отчёт моноширинным шрифтом), справа —
      вкладки графиков;
    - внизу — индикатор выполнения и строка состояния.
    """

    ## @brief Подписи способов деления и их коды в FnnConfig.split.
    SPLITS = {"по людям": "user", "случайно 70/30": "random"}
    ## @brief Подписи нормировок ядер и их коды в FnnConfig.kernel_norm.
    NORMS = {"длина 1": "len", "сумма 1": "sum"}

    def __init__(self, master: tk.Misc, plot_titles: Sequence[str]):
        """!
        @brief Строит окно.
        @param master Главное окно.
        @param plot_titles Названия вкладок графиков.
        """
        super().__init__(master, "UJIndoorLoc — локализация: класс через SVD, комната через ядра БНС",
                         "1400x860")
        bar = self.make_bar()
        ## @brief Сохранение графиков.
        self.btn_png = self.add_button(bar, "Сохранить графики", None, side=tk.RIGHT, padx=4)
        ## @brief Сохранение отчёта.
        self.btn_report = self.add_button(bar, "Сохранить отчёт", None, side=tk.RIGHT, padx=4)

        self.add_label(bar, "Деление:")
        ## @brief Способ деления (подпись из SPLITS).
        self.split_var = tk.StringVar(value="по людям")
        self.add_combobox(bar, self.split_var, 14, list(self.SPLITS), padx=(2, 10))
        self.add_label(bar, "Ранг SVD:")
        ## @brief Ранг SVD уровня 1.
        self.rank_var = tk.IntVar(value=5)
        self.add_spinbox(bar, self.rank_var, 1, 50, 1, 4, padx=(2, 10))
        self.add_label(bar, "Степень d:")
        ## @brief Степень d строк H уровня 2.
        self.degree_var = tk.IntVar(value=1)
        self.add_spinbox(bar, self.degree_var, 0, 3, 1, 3, padx=(2, 10))
        self.add_label(bar, "Ядра:")
        ## @brief Нормировка ядер (подпись из NORMS).
        self.norm_var = tk.StringVar(value="длина 1")
        self.add_combobox(bar, self.norm_var, 9, list(self.NORMS), padx=(2, 10))
        ## @brief Кнопка запуска.
        self.btn_run = self.add_button(bar, "Запустить", None, padx=4)
        ## @brief Открытие окна «Проверка отпечатка».
        self.btn_check = self.add_button(bar, "Проверка отпечатка…", None, padx=4)

        status_bar = ttk.Frame(self.window, padding=(8, 2))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        ## @brief Индикатор выполнения.
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=160)
        ## @brief Текст строки состояния.
        self.status = tk.StringVar(value="Выберите параметры и нажмите «Запустить».")
        ttk.Label(status_bar, textvariable=self.status).pack(side=tk.LEFT)

        paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        left = ttk.Frame(paned)
        ## @brief Консоль.
        self.text = tk.Text(left, wrap="none", font="TkFixedFont", width=70,
                            state="disabled")
        ys = ttk.Scrollbar(left, orient="vertical", command=self.text.yview)
        xs = ttk.Scrollbar(left, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        xs.pack(side=tk.BOTTOM, fill=tk.X)
        ys.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        paned.add(left, weight=2)

        ## @brief Вкладки графиков.
        self.notebook = ttk.Notebook(paned)
        paned.add(self.notebook, weight=3)
        ## @brief Полотна графиков по названию вкладки.
        self.panels: Dict[str, FigurePanel] = {}
        for title in plot_titles:
            panel = FigurePanel(self.notebook, figsize=(8, 5.5), pack_frame=False)
            self.notebook.add(panel.frame, text=title)
            self.panels[title] = panel

    def bind_commands(self, run: Callable, check: Callable, report: Callable,
                      png: Callable) -> None:
        """!
        @brief Назначает команды кнопкам.
        @param run «Запустить».
        @param check «Проверка отпечатка…».
        @param report «Сохранить отчёт».
        @param png «Сохранить графики».
        """
        self.btn_run.configure(command=run)
        self.btn_check.configure(command=check)
        self.btn_report.configure(command=report)
        self.btn_png.configure(command=png)

    @property
    def split(self) -> str:
        """!
        @brief Выбранный способ деления.
        @return "user" или "random".
        """
        return self.SPLITS[self.split_var.get()]

    @split.setter
    def split(self, code: str) -> None:
        """!
        @brief Установить способ деления.
        @param code "user" или "random".
        """
        for label, c in self.SPLITS.items():
            if c == code:
                self.split_var.set(label)

    @property
    def kernel_norm(self) -> str:
        """!
        @brief Выбранная нормировка ядер.
        @return "len" или "sum".
        """
        return self.NORMS[self.norm_var.get()]

    @kernel_norm.setter
    def kernel_norm(self, code: str) -> None:
        """!
        @brief Установить нормировку ядер.
        @param code "len" или "sum".
        """
        for label, c in self.NORMS.items():
            if c == code:
                self.norm_var.set(label)

    # --------------------------- консоль ----------------------------------
    def clear_log(self) -> None:
        """!
        @brief Очищает консоль.
        """
        self.text.configure(state="normal")
        self.text.delete("1.0", tk.END)
        self.text.configure(state="disabled")

    def append_log(self, line: str) -> None:
        """!
        @brief Добавляет строку в консоль и прокручивает вниз.
        @param line Строка.
        """
        self.text.configure(state="normal")
        self.text.insert(tk.END, line + "\n")
        self.text.see(tk.END)
        self.text.configure(state="disabled")

    def log_text(self) -> str:
        """!
        @brief Весь текст консоли.
        @return Строка.
        """
        return self.text.get("1.0", tk.END)

    # --------------------------- состояние --------------------------------
    def set_running(self, running: bool) -> None:
        """!
        @brief Переключает окно в режим «идёт расчёт» и обратно.
        @param running True — запущено.
        """
        self.btn_run.configure(state="disabled" if running else "normal")
        if running:
            self.progress.pack(side=tk.RIGHT)
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.pack_forget()

    def set_status(self, text: str) -> None:
        """!
        @brief Текст строки состояния.
        @param text Строка.
        """
        self.status.set(text)

    # --------------------------- диалоги ----------------------------------
    def ask_directory(self) -> Optional[str]:
        """!
        @brief Диалог выбора папки.
        @return Путь или None.
        """
        return filedialog.askdirectory(parent=self.window, title="Папка для графиков") or None

    def ask_save_report(self) -> Optional[str]:
        """!
        @brief Диалог сохранения отчёта.
        @return Путь или None.
        """
        return filedialog.asksaveasfilename(
            parent=self.window, title="Сохранить отчёт", defaultextension=".txt",
            initialfile="fnn_report.txt",
            filetypes=[("Текст", "*.txt"), ("Все файлы", "*.*")]) or None

    def show_error(self, title: str, text: str) -> None:
        """!
        @brief Окно ошибки.
        @param title Заголовок.
        @param text Текст.
        """
        messagebox.showerror(title, text, parent=self.window)

    def show_info(self, title: str, text: str) -> None:
        """!
        @brief Информационное окно.
        @param title Заголовок.
        @param text Текст.
        """
        messagebox.showinfo(title, text, parent=self.window)
