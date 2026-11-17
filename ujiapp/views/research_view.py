# -*- coding: utf-8 -*-
"""!
@file research_view.py
@brief Окно «Исследование редукции»: параметры, текстовый отчёт и графики.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, Optional, Sequence

from ..mvc import FigurePanel, View


class ResearchView(View):
    """!
    @brief Виджеты окна исследования.

    @details
    - верхняя панель: размерности M, ранги r, число повторов замера
      времени, флажки «эталоны» и «GPU», кнопка «Запустить», справа —
      «Сохранить отчёт» и «Сохранить графики» (PNG всех вкладок);
    - вторая панель: путь к валидационной выборке и кнопка выбора файла;
    - слева — текстовый отчёт моноширинным шрифтом (как вывод скрипта в
      консоль), справа — вкладки с графиками, у каждого своя панель навигации;
    - внизу — индикатор выполнения и строка состояния.
    """

    def __init__(self, master: tk.Misc, plot_titles: Sequence[str],
                 ranks_text: str, m_text: str, repeats: int, val_path: str):
        """!
        @brief Строит окно.
        @param master Главное окно.
        @param plot_titles Названия вкладок графиков (по порядку).
        @param ranks_text Начальный текст поля рангов.
        @param m_text Начальный текст поля размерностей M.
        @param repeats Начальное число повторов замера времени.
        @param val_path Начальный путь к валидации.
        """
        super().__init__(master, "UJIndoorLoc — исследование: отбор WAP по Фишеру и SVD",
                         "1400x860")
        bar = self.make_bar()
        ## @brief Сохранение графиков (упаковано первым, чтобы не сжималось).
        self.btn_png = self.add_button(bar, "Сохранить графики", None, side=tk.RIGHT, padx=4)
        ## @brief Сохранение отчёта.
        self.btn_report = self.add_button(bar, "Сохранить отчёт", None, side=tk.RIGHT, padx=4)
        self.add_label(bar, "M:")
        ## @brief Текст поля размерностей M.
        self.m_var = tk.StringVar(value=m_text)
        self.add_entry(bar, self.m_var, 30, padx=(2, 10))
        self.add_label(bar, "r:")
        ## @brief Текст поля рангов.
        self.ranks_var = tk.StringVar(value=ranks_text)
        self.add_entry(bar, self.ranks_var, 22, padx=(2, 10))
        self.add_label(bar, "Повторов замера:")
        ## @brief Число повторов замера времени.
        self.repeats_var = tk.IntVar(value=repeats)
        self.add_spinbox(bar, self.repeats_var, 1, 50, 1, 4, padx=(2, 10))
        ## @brief Флажок исследования эталонов.
        self.proto_on = tk.BooleanVar(value=True)
        self.add_checkbutton(bar, "эталоны", self.proto_on, padx=(0, 10))
        ## @brief Флажок исследования параллельного распознавания (CPU/GPU).
        self.parallel_on = tk.BooleanVar(value=True)
        self.add_checkbutton(bar, "GPU", self.parallel_on, padx=(0, 10))
        ## @brief Кнопка запуска.
        self.btn_run = self.add_button(bar, "Запустить", None, padx=4)

        bar2 = self.make_bar(padding=(6, 0, 6, 6))
        self.add_label(bar2, "Валидация:")
        ## @brief Путь к валидации.
        self.val_var = tk.StringVar(value=val_path)
        self.add_label(bar2, textvariable=self.val_var, padx=(2, 10))
        ## @brief Кнопка выбора файла валидации.
        self.btn_val = self.add_button(bar2, "Файл валидации…", None)

        status_bar = ttk.Frame(self.window, padding=(8, 2))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        ## @brief Индикатор выполнения.
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=160)
        ## @brief Текст строки состояния.
        self.status = tk.StringVar(value="Нажмите «Запустить».")
        ttk.Label(status_bar, textvariable=self.status).pack(side=tk.LEFT)

        paned = ttk.PanedWindow(self.window, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(paned)
        ## @brief Текстовый отчёт.
        self.text = tk.Text(left, wrap="none", font="TkFixedFont", width=60,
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

    def bind_commands(self, run: Callable, report: Callable, png: Callable,
                      val: Callable) -> None:
        """!
        @brief Назначает команды кнопкам.
        @param run «Запустить».
        @param report «Сохранить отчёт».
        @param png «Сохранить графики».
        @param val «Файл валидации…».
        """
        self.btn_run.configure(command=run)
        self.btn_report.configure(command=report)
        self.btn_png.configure(command=png)
        self.btn_val.configure(command=val)

    # --------------------------- отчёт ------------------------------------
    def clear_log(self) -> None:
        """!
        @brief Очищает текстовый отчёт.
        """
        self.text.configure(state="normal")
        self.text.delete("1.0", tk.END)
        self.text.configure(state="disabled")

    def append_log(self, line: str) -> None:
        """!
        @brief Добавляет строку в отчёт и прокручивает вниз.
        @param line Строка (может содержать переводы строк).
        """
        self.text.configure(state="normal")
        self.text.insert(tk.END, line + "\n")
        self.text.see(tk.END)
        self.text.configure(state="disabled")

    def log_text(self) -> str:
        """!
        @brief Весь текст отчёта.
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

    def select_tab(self, title: str) -> None:
        """!
        @brief Открывает вкладку графика.
        @param title Название вкладки.
        """
        self.notebook.select(self.panels[title].frame)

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
            initialfile="svd_fisher_report.txt",
            filetypes=[("Текст", "*.txt"), ("Все файлы", "*.*")]) or None

    def ask_val_file(self) -> Optional[str]:
        """!
        @brief Диалог выбора CSV валидации.
        @return Путь или None.
        """
        return filedialog.askopenfilename(
            parent=self.window, title="ValidationData.csv",
            filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")]) or None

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
