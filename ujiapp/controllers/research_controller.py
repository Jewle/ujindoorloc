# -*- coding: utf-8 -*-
"""!
@file research_controller.py
@brief Контроллер окна исследования редукции (SVD, compact, Фишер).
"""

import os
import tkinter as tk

from ..models import ResearchModel
from ..mvc import Controller
from ..research import ExperimentConfig, ExperimentReport, parse_int_list
from ..research_plots import ResearchPlotter
from ..views.research_view import ResearchView


class ResearchController(Controller):
    """!
    @brief Связывает ResearchModel, ResearchView и ResearchPlotter.

    @details «Запустить» читает параметры из окна, запускает эксперимент в
    рабочем потоке модели и раз в 100 мс забирает из модели новые строки
    отчёта. По окончании рисует все графики на вкладках. Модель живёт в
    главном контроллере, поэтому после закрытия и повторного открытия окна
    последний отчёт и графики показываются снова.
    """

    ## @brief Период опроса модели, мс.
    POLL_MS = 100
    ## @brief Ширина поля «rank=…» в отчёте окна (в консоли — 68).
    GUI_NAME_WIDTH = 9
    ## @brief Имена PNG-файлов для вкладок (в порядке ResearchPlotter.TITLES).
    FILE_NAMES = ["01_accuracy_vs_rank", "02_recognition_time", "03_train_time",
                  "04_mmax_by_class", "05_fisher_scores", "06_fisher_grid",
                  "07_fisher_vs_k", "08_userid_folds",
                  "09_prototype_accuracy", "10_prototypes"]

    def __init__(self, model: ResearchModel, view: ResearchView):
        """!
        @brief Создаёт контроллер.
        @param model Модель исследования.
        @param view Окно исследования.
        """
        super().__init__(model, view)
        ## @brief Рисовальщик графиков.
        self.plotter = ResearchPlotter()
        self._polling = False
        view.bind_commands(self.run, self.save_report, self.save_png, self.choose_val)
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
    def open(cls, model: ResearchModel, master: tk.Misc) -> "ResearchController":
        """!
        @brief Создаёт окно и контроллер.
        @param model Модель исследования.
        @param master Главное окно.
        @return Контроллер.
        """
        cfg = model.cfg
        view = ResearchView(master, ResearchPlotter.TITLES,
                            ", ".join(str(r) for r in cfg.ranks),
                            ", ".join(str(k) for k in cfg.fisher_sizes),
                            model.val_path)
        view.group_var.set(cfg.group_check)
        view.fisher_on.set(cfg.fisher)
        view.proto_on.set(cfg.prototypes)
        return cls(model, view)

    # ---------------------------- команды --------------------------------
    def run(self) -> None:
        """!
        @brief Читает параметры и запускает эксперимент.
        """
        if self.model.running:
            return
        try:
            ranks = parse_int_list(self.view.ranks_var.get())
            sizes = (parse_int_list(self.view.fisher_var.get())
                     if self.view.fisher_on.get() else [])
        except ValueError as exc:
            self.view.show_error("Параметры", f"Неверный список чисел: {exc}")
            return
        self.model.cfg = ExperimentConfig(ranks=ranks, fisher_sizes=sizes,
                                          group_check=self.view.group_var.get(),
                                          fisher=self.view.fisher_on.get(),
                                          prototypes=self.view.proto_on.get(),
                                          name_width=self.GUI_NAME_WIDTH)
        self.model.start()
        self._start_polling()

    def choose_val(self) -> None:
        """!
        @brief Выбор файла валидации.
        """
        path = self.view.ask_val_file()
        if path:
            self.model.set_val_path(path)
            self.view.val_var.set(path)

    def save_report(self) -> None:
        """!
        @brief Сохраняет текстовый отчёт в файл.
        """
        path = self.view.ask_save_report()
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.view.log_text())
            self.view.set_status(f"Отчёт сохранён: {path}")

    def save_png(self) -> None:
        """!
        @brief Сохраняет все графики в PNG.
        """
        if self.model.report is None:
            self.view.show_info("PNG", "Сначала запустите исследование.")
            return
        out = self.view.ask_directory()
        if not out:
            return
        for title, fname in zip(ResearchPlotter.TITLES, self.FILE_NAMES):
            self.view.panels[title].fig.savefig(os.path.join(out, fname + ".png"),
                                                dpi=150, bbox_inches="tight")
        self.view.show_info("Готово", f"Сохранено графиков: {len(self.FILE_NAMES)}\n{out}")

    def close(self) -> None:
        """!
        @brief Закрытие окна: отписка от модели (расчёт, если идёт, доработает).
        """
        self._polling = False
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
        @brief Расчёт начался: очистить отчёт, включить индикатор.
        """
        self.view.clear_log()
        self.view.set_running(True)
        self.view.set_status("Идёт расчёт…")

    def _on_log(self, line: str) -> None:
        """!
        @brief Новая строка отчёта.
        @param line Строка.
        """
        self.view.append_log(line)

    def _on_finished(self, report: ExperimentReport) -> None:
        """!
        @brief Расчёт завершён: нарисовать графики.
        @param report Отчёт.
        """
        self.view.set_running(False)
        self._draw_plots(report)
        self.view.set_status(f"Готово за {report.total_time:.2f} c.")

    def _on_failed(self, error: Exception) -> None:
        """!
        @brief Ошибка расчёта: показать её в отчёте и окне.
        @param error Исключение.
        """
        self.view.set_running(False)
        self.view.append_log(f"\nОШИБКА: {error}")
        self.view.set_status("Ошибка, подробности в отчёте.")
        self.view.show_error("Исследование", str(error))

    def _draw_plots(self, report: ExperimentReport) -> None:
        """!
        @brief Рисует все графики отчёта на вкладках.
        @param report Отчёт.
        """
        for title, draw in self.plotter.plots().items():
            panel = self.view.panels[title]
            draw(panel.fig, report)
            panel.draw_idle()
