# -*- coding: utf-8 -*-
"""!
@file prototype_controller.py
@brief Контроллер окна «Эталон класса».
"""

import os

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..mvc import Controller
from ..prototype import ClassPrototype, ClassPrototypeBuilder, ClassPrototypePlotter
from ..views.prototype_view import PrototypeView


class PrototypeController(Controller):
    """!
    @brief Связывает ViewerModel, PrototypeView и библиотеку prototype.

    @details Как и heatmap, окно следует за классом главного окна (событие
    "redrawn"), ◀ ▶ просят главный контроллер перейти к соседнему классу.
    Наведение на столбик показывает WAP и его значение в эталоне.
    """

    def __init__(self, main, view: PrototypeView):
        """!
        @brief Создаёт контроллер и рисует эталон текущего класса.
        @param main MainController.
        @param view Окно эталона.
        """
        super().__init__(main.model, view)
        ## @brief Главный контроллер.
        self.main = main
        ## @brief Расчёт эталонов.
        self.builder = ClassPrototypeBuilder(main.model.ds)
        ## @brief Рисовальщик.
        self.plotter = ClassPrototypePlotter(main.model.ds.wap_cols)
        ## @brief Оси графика.
        self.ax = None
        ## @brief Текущий эталон.
        self.proto: ClassPrototype = None
        view.bind_commands(lambda: main.step_class(-1), lambda: main.step_class(+1),
                           self.refresh, self.export_all)
        view.panel.connect("motion_notify_event", self._on_motion)
        view.on_close(self.detach)
        self.listen("redrawn", self._on_redrawn)
        self.refresh()

    @classmethod
    def open(cls, main) -> "PrototypeController":
        """!
        @brief Создаёт окно и контроллер.
        @param main MainController.
        @return Контроллер.
        """
        return cls(main, PrototypeView(main.view.window))

    def _on_redrawn(self) -> None:
        """!
        @brief Главное окно перерисовано — обновить эталон.
        """
        if self.view.exists():
            self.refresh()
        else:
            self.detach()

    def refresh(self) -> None:
        """!
        @brief Пересчитывает и рисует эталон текущего класса.
        """
        idx, title = self.model.class_subset()
        self.proto = self.builder.build(idx, self.view.norm_mode())
        self.ax = self.plotter.draw(self.view.panel.fig, self.proto, title)
        self.view.set_status("наведите на столбик — WAP и среднее нормированное значение")
        self.view.panel.draw_idle()

    def _on_motion(self, event) -> None:
        """!
        @brief Подсказка: WAP под курсором и его значение в эталоне.
        @param event Событие мыши matplotlib.
        """
        j = self.plotter.wap_at(self.ax, self.proto, event)
        if j is None:
            return
        v = self.proto.vector[j]
        extra = "" if v > 0 else " (не виден в классе)"
        self.view.set_status(f"{self.model.ds.wap_cols[j]}: {v:.4f}{extra}")

    def export_all(self) -> None:
        """!
        @brief Сохраняет PNG эталона для каждого класса.
        """
        out = self.view.ask_directory()
        if not out:
            return
        fig = Figure(figsize=(12, 6), dpi=100)
        FigureCanvasAgg(fig)
        n = 0
        mode = self.view.norm_mode()
        for idx, title, fname in self.model.all_classes():
            self.plotter.draw(fig, self.builder.build(idx, mode), title)
            fig.savefig(os.path.join(out, fname.replace("heatmap_", "prototype_")),
                        bbox_inches="tight")
            n += 1
            self.view.set_status(f"сохранено {n}")
            self.view.update_idletasks()
        self.view.show_info("Готово", f"Сохранено эталонов: {n}\n{out}")
