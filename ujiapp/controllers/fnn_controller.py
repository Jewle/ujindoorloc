# -*- coding: utf-8 -*-
"""!
@file fnn_controller.py
@brief Контроллер окна «БНС» (класс через SVD, комната через ядра БНС).
"""

import os
import tkinter as tk
from typing import Optional

from ..fnn_plots import FnnPlotter
from ..fnn_research import FnnConfig, FnnReport
from ..models import FnnModel
from .fnn_check_controller import FnnCheckController
from ..mvc import Controller
from ..views.fnn_view import FnnView


class FnnController(Controller):
    """!
    @brief Связывает FnnModel, FnnView и FnnPlotter.

    @details «Запустить» читает параметры, запускает расчёт в рабочем потоке
    модели и раз в 100 мс выводит новые строки в консоль. По окончании рисует
    графики. Модель живёт в главном контроллере, поэтому после повторного
    открытия окна показывается последний результат.
    """

    ## @brief Период опроса модели, мс.
    POLL_MS = 100
    ## @brief Имена PNG-файлов вкладок (в порядке FnnPlotter.TITLES).
    FILE_NAMES = ["fnn_01_accuracy", "fnn_02_degree", "fnn_03_per_class"]

    def __init__(self, model: FnnModel, view: FnnView):
        """!
        @brief Создаёт контроллер.
        @param model Модель окна.
        @param view Окно.
        """
        super().__init__(model, view)
        ## @brief Рисовальщик графиков.
        self.plotter = FnnPlotter()
        self._polling = False
        ## @brief Окно «Проверка отпечатка» (одно на окно «БНС»).
        self.checker: Optional[FnnCheckController] = None
        cfg = model.cfg
        view.rank_var.set(cfg.rank)
        view.degree_var.set(cfg.degree)
        view.kernel_norm = cfg.kernel_norm
        view.split = cfg.split
        view.bind_commands(self.run, self.open_check, self.save_report, self.save_png)
        view.on_close(self.close)
        self.listen("started", self._on_started)
        self.listen("log", self._on_log)
        self.listen("finished", self._on_finished)
        self.listen("failed", self._on_failed)
        if model.report is not None:
            for line in model.report.log_lines:
                view.append_log(line)
            self._draw_plots(model.report)
            view.set_status("Показан последний результат.")
        if model.running:
            view.set_running(True)
            view.set_status("Идёт расчёт…")
            self._start_polling()

    @classmethod
    def open(cls, model: FnnModel, master: tk.Misc) -> "FnnController":
        """!
        @brief Создаёт окно и контроллер.
        @param model Модель окна.
        @param master Главное окно.
        @return Контроллер.
        """
        return cls(model, FnnView(master, FnnPlotter.TITLES))

    # ---------------------------- команды --------------------------------
    def run(self) -> None:
        """!
        @brief Читает параметры и запускает расчёт.
        """
        if self.model.running:
            return
        try:
            rank = int(self.view.rank_var.get())
            degree = int(self.view.degree_var.get())
        except (ValueError, tk.TclError) as exc:
            self.view.show_error("Параметры", f"Неверное число: {exc}")
            return
        if rank < 1:
            self.view.show_error("Параметры", "Ранг SVD должен быть не меньше 1.")
            return
        if not 0 <= degree <= 3:
            self.view.show_error("Параметры", "Степень d — от 0 до 3.")
            return
        self.model.cfg = FnnConfig(rank=rank, degree=degree, kernel_norm=self.view.kernel_norm,
                                   split=self.view.split)
        self.model.start()
        self._start_polling()

    def open_check(self) -> None:
        """!
        @brief Открывает окно «Проверка отпечатка» или поднимает уже открытое.
        """
        if self.model.report is None or self.model.report.system is None:
            self.view.show_info("Проверка отпечатка", "Сначала нажмите «Запустить».")
            return
        if self.checker is not None and self.checker.view.exists():
            self.checker.view.lift()
            return
        self.checker = FnnCheckController.open(self.model, self.view.window)

    def save_report(self) -> None:
        """!
        @brief Сохраняет текст консоли в файл.
        """
        path = self.view.ask_save_report()
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.view.log_text())
            self.view.set_status(f"Отчёт сохранён: {path}")

    def save_png(self) -> None:
        """!
        @brief Сохраняет графики всех вкладок в PNG.
        """
        if self.model.report is None:
            self.view.show_info("Сохранить графики", "Сначала нажмите «Запустить».")
            return
        out = self.view.ask_directory()
        if not out:
            return
        for title, fname in zip(FnnPlotter.TITLES, self.FILE_NAMES):
            self.view.panels[title].fig.savefig(os.path.join(out, fname + ".png"),
                                                dpi=150, bbox_inches="tight")
        self.view.show_info("Готово", f"Сохранено графиков: {len(self.FILE_NAMES)}\n{out}")

    def close(self) -> None:
        """!
        @brief Закрытие окна: отписка от модели (расчёт, если идёт, доработает).
        """
        self._polling = False
        if self.checker is not None:
            self.checker.detach()
        self.detach()

    # ---------------------------- события модели -------------------------
    def _start_polling(self) -> None:
        """!
        @brief Запускает периодический опрос модели.
        """
        if not self._polling:
            self._polling = True
            self.view.after(self.POLL_MS, self._poll)

    def _poll(self) -> None:
        """!
        @brief Один шаг опроса: забрать события модели, повторить, пока идёт расчёт.
        """
        if not self._polling or not self.view.exists():
            return
        self.model.poll()
        if self.model.running or self.model.pending():
            self.view.after(self.POLL_MS, self._poll)
        else:
            self._polling = False

    def _on_started(self) -> None:
        """!
        @brief Расчёт начался: очистить консоль, включить индикатор.
        """
        self.view.clear_log()
        self.view.set_running(True)
        self.view.set_status("Идёт расчёт…")

    def _on_log(self, line: str) -> None:
        """!
        @brief Новая строка консоли.
        @param line Строка.
        """
        self.view.append_log(line)

    def _on_finished(self, report: FnnReport) -> None:
        """!
        @brief Расчёт завершён: нарисовать графики.
        @param report Отчёт.
        """
        self.view.set_running(False)
        self._draw_plots(report)
        self.view.set_status(f"Готово за {report.total_time:.1f} c.")

    def _on_failed(self, error: Exception) -> None:
        """!
        @brief Ошибка расчёта: показать её в консоли и окне.
        @param error Исключение.
        """
        self.view.set_running(False)
        self.view.append_log(f"\nОШИБКА: {error}")
        self.view.set_status("Ошибка, подробности в консоли.")
        self.view.show_error("БНС", str(error))

    def _draw_plots(self, report: FnnReport) -> None:
        """!
        @brief Рисует графики отчёта на вкладках.
        @param report Отчёт.
        """
        for title, draw in self.plotter.plots().items():
            panel = self.view.panels[title]
            draw(panel.fig, report)
            panel.draw_idle()
