# -*- coding: utf-8 -*-
"""!
@file heatmap_controller.py
@brief Контроллер окна «Heatmap класса».
"""

import os

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .. import config
from ..heatmap import ClassHeatmapData, ClassHeatmapRenderer
from ..mvc import Controller
from ..views.heatmap_view import HeatmapView


class HeatmapController(Controller):
    """!
    @brief Связывает ViewerModel, HeatmapView и библиотеку heatmap.

    @details Подписан на событие модели "redrawn": когда главное окно
    перерисовывается (другой класс), тепловая карта обновляется. ◀ ▶ просят
    главный контроллер перейти к соседнему классу. Наведение показывает
    точку/SpaceID/WAP/RSSI в строке состояния, клик открывает вектор RSSI.
    """

    def __init__(self, main, view: HeatmapView):
        """!
        @brief Создаёт контроллер и рисует первую карту.
        @param main MainController (источник модели и окна вектора RSSI).
        @param view Окно тепловой карты.
        """
        super().__init__(main.model, view)
        ## @brief Главный контроллер.
        self.main = main
        ## @brief Рисовальщик.
        self.renderer = ClassHeatmapRenderer(main.model.ds)
        ## @brief Оси текущей карты.
        self.ax = None
        ## @brief Данные текущей карты.
        self.data: ClassHeatmapData = None

        view.bind_commands(lambda: main.step_class(-1), lambda: main.step_class(+1),
                           self.refresh, self.export_all)
        view.panel.connect("motion_notify_event", self._on_motion)
        view.panel.connect("button_press_event", self._on_click)
        view.on_close(self.detach)
        self.listen("redrawn", self._on_redrawn)
        self.refresh()

    @classmethod
    def open(cls, main) -> "HeatmapController":
        """!
        @brief Создаёт окно и контроллер.
        @param main MainController.
        @return Контроллер.
        """
        return cls(main, HeatmapView(main.view.window))

    def _on_redrawn(self) -> None:
        """!
        @brief Главное окно перерисовано — обновить карту, если окно открыто.
        """
        if self.view.exists():
            self.refresh()
        else:
            self.detach()

    def refresh(self) -> None:
        """!
        @brief Перерисовывает тепловую карту текущего класса.
        """
        idx, title = self.model.class_subset()
        self.ax, self.data = self.renderer.draw(
            self.view.panel.fig, idx, title, self.view.only_seen.get(),
            self.view.sort_mode())
        self.view.set_status("наведите на ячейку — точка/WAP/RSSI; клик — вектор RSSI точки")
        self.view.panel.draw_idle()

    def _on_motion(self, event) -> None:
        """!
        @brief Подсказка в строке состояния для ячейки под курсором.
        @param event Событие мыши matplotlib.
        """
        cell = ClassHeatmapRenderer.cell_at(self.ax, self.data, event)
        if cell is None:
            return
        r, c = cell
        ds = self.model.ds
        df_idx = int(self.data.rows[r])
        val = self.data.mat[r, c]
        rssi = "не обнаружен" if np.ma.is_masked(val) else f"{int(val)} дБм"
        parts = [f"точка #{df_idx}"]
        if ds.cols.space is not None:
            parts.append(f"SpaceID {int(ds.value(df_idx, ds.cols.space))}")
        if ds.cols.relpos is not None:
            rp = int(ds.value(df_idx, ds.cols.relpos))
            parts.append(config.RELPOS_SHORT.get(rp, f"relpos {rp}"))
        parts.append(f"{ds.wap_cols[self.data.cols[c]]}: {rssi}")
        self.view.set_status(" | ".join(parts))

    def _on_click(self, event) -> None:
        """!
        @brief Клик по ячейке -> окно вектора RSSI точки.
        @param event Событие мыши matplotlib.
        """
        cell = ClassHeatmapRenderer.cell_at(self.ax, self.data, event)
        if cell is None or event.dblclick or event.button != 1:
            return
        if self.view.panel.navigation_active():
            return                                # режим зума/панорамы
        self.main.show_detail(int(self.data.rows[cell[0]]))

    def export_all(self) -> None:
        """!
        @brief Сохраняет PNG тепловой карты для каждого класса (здание, этаж).
        """
        out = self.view.ask_directory()
        if not out:
            return
        fig = Figure(figsize=(12, 8), dpi=100)
        FigureCanvasAgg(fig)
        n = 0
        for idx, title, fname in self.model.all_classes():
            self.renderer.draw(fig, idx, title, self.view.only_seen.get(),
                               self.view.sort_mode())
            fig.savefig(os.path.join(out, fname), bbox_inches="tight")
            n += 1
            self.view.set_status(f"сохранено {n}: {fname}")
            self.view.update_idletasks()
        self.view.show_info("Готово", f"Сохранено тепловых карт: {n}\n{out}")
